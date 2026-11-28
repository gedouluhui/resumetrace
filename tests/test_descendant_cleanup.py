"""Real descendant-process cleanup across the owned worker boundary."""
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from resumetrace import audit_resume
from resumetrace import engine


def _pid_is_alive(pid):
    if os.name == 'nt':
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.WaitForSingleObject.restype = ctypes.c_uint32
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
        handle = kernel32.OpenProcess(0x00100000 | 0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no such PID
        try:
            return kernel32.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        state = Path(f'/proc/{pid}/stat').read_text().rpartition(') ')[2].split()[0]
    except (OSError, IndexError):
        return True
    return state != 'Z'


def _force_kill(pid):
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _write_proc_stat(root, pid, state, pgrp):
    directory = root / str(pid)
    directory.mkdir()
    # Parentheses inside comm must not shift the state/pgrp fields.
    (directory / 'stat').write_text(
        f'{pid} (worker ) name) {state} 1 {pgrp} {pgrp} 0 -1 0 0 0 0 0 0 0 0 0 0\n',
        encoding='utf-8')


class PosixGroupVerificationTests(unittest.TestCase):
    def test_zombie_only_proc_group_is_gone_but_live_member_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_proc_stat(root, 101, 'Z', 4242)
            _write_proc_stat(root, 102, 'S', 4343)
            with patch.object(engine.sys, 'platform', 'linux'), \
                    patch.object(engine.os, 'killpg', return_value=None, create=True) as killpg:
                self.assertFalse(engine._posix_group_exists(4242, proc_root=root))
                self.assertTrue(engine._posix_group_exists(4343, proc_root=root))
                self.assertFalse(engine._posix_group_exists(4444, proc_root=root))
            killpg.assert_not_called()

    def test_proc_stat_with_non_utf8_comm_detects_live_member(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            directory = root / '101'
            directory.mkdir()
            (directory / 'stat').write_bytes(
                b'101 (worker \xff) S 1 4242 4242 0 -1 0 0 0 0 0 0 0 0 0 0 0\n')
            with patch.object(engine.sys, 'platform', 'linux'):
                self.assertTrue(engine._posix_group_exists(4242, proc_root=root))

    def test_ps_fallback_ignores_zombies_and_detects_live_members(self):
        output = ('101 Z 4242\n102 S 4343\n103 R 4343\n')
        with patch.object(engine.sys, 'platform', 'darwin'), \
                patch.object(engine.subprocess, 'run', return_value=Mock(
                    returncode=0, stdout=output)) as run, \
                patch.object(engine.os, 'killpg', return_value=None, create=True) as killpg:
            self.assertFalse(engine._posix_group_exists(4242))
            self.assertTrue(engine._posix_group_exists(4343))
            self.assertFalse(engine._posix_group_exists(4444))
        self.assertEqual(run.call_args.args[0], ['ps', '-eo', 'pid=,stat=,pgid='])
        killpg.assert_not_called()

    def test_enumeration_failure_falls_back_to_killpg(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_proc_stat(root, 101, 'S', 4242)
            with patch.object(engine.sys, 'platform', 'linux'), \
                    patch.object(engine.Path, 'read_text', side_effect=PermissionError), \
                    patch.object(engine.subprocess, 'run', side_effect=OSError), \
                    patch.object(engine.os, 'killpg', return_value=None, create=True) as killpg:
                self.assertTrue(engine._posix_group_exists(4242, proc_root=root))
            killpg.assert_called_once_with(4242, 0)
            with patch.object(engine.sys, 'platform', 'darwin'), \
                    patch.object(engine.subprocess, 'run', side_effect=OSError), \
                    patch.object(engine.os, 'killpg', side_effect=ProcessLookupError, create=True):
                self.assertFalse(engine._posix_group_exists(4242))


class WindowsTerminationRaceTests(unittest.TestCase):
    def test_kill_succeeds_when_process_exits_before_terminate(self):
        child = object.__new__(engine._WindowsOwnedProcess)
        child._kernel32 = Mock()
        child._process = object()
        child._command = ['worker']
        child.returncode = None
        # First poll: running. TerminateProcess: fails. Re-poll after failure: exited.
        child._kernel32.WaitForSingleObject.side_effect = [258, 0]
        child._kernel32.TerminateProcess.return_value = False

        def set_exit_code(_handle, code):
            code._obj.value = 0
            return True

        child._kernel32.GetExitCodeProcess.side_effect = set_exit_code
        child.kill()
        self.assertEqual(child.returncode, 0)

    def test_kill_reports_failure_when_process_is_still_running(self):
        child = object.__new__(engine._WindowsOwnedProcess)
        child._kernel32 = Mock()
        child._process = object()
        child._command = ['worker']
        child.returncode = None
        child._kernel32.WaitForSingleObject.return_value = 258
        child._kernel32.TerminateProcess.return_value = False
        with patch.object(engine, '_windows_os_error', return_value=OSError('terminate failed')):
            with self.assertRaisesRegex(OSError, 'terminate failed'):
                child.kill()
        self.assertIsNone(child.returncode)


class DescendantCleanupTests(unittest.TestCase):
    def test_timeout_reaps_owned_descendant(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            factory = root / 'descendant_factory.py'
            evidence = root / 'descendant.json'
            factory.write_text(
                "import json, subprocess, sys, time\n"
                "from pathlib import Path\n"
                "def make(config):\n"
                "    executable = getattr(sys, '_base_executable', sys.executable)\n"
                "    child = subprocess.Popen([executable, '-c', 'import time; time.sleep(90)'],\n"
                "                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,\n"
                "                            stderr=subprocess.DEVNULL)\n"
                "    Path(config['evidence']).write_text(json.dumps({'descendant_pid': child.pid}))\n"
                "    time.sleep(90)\n",
                encoding='utf-8')
            source = str(Path(__file__).resolve().parents[1] / 'src')
            pythonpath = os.pathsep.join(filter(None, (str(root), source, os.environ.get('PYTHONPATH'))))
            with patch.dict(os.environ, {'PYTHONPATH': pythonpath}):
                # Allow a cold Torch import before the fixture starts its child.
                report = audit_resume('descendant_factory:make',
                                      factory_config={'evidence': str(evidence)}, timeout=15)
            self.assertTrue(evidence.is_file(), report)
            descendant_pid = json.loads(evidence.read_text(encoding='utf-8'))['descendant_pid']
            self.addCleanup(_force_kill, descendant_pid)
            self.assertEqual(report['status'], 'INVALID', report)
            self.assertEqual(report['error']['reason'], 'worker_timeout')
            deadline = time.monotonic() + 5
            while _pid_is_alive(descendant_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(_pid_is_alive(descendant_pid),
                             f'owned descendant {descendant_pid} survived worker timeout')

    def test_unverified_descendant_cleanup_invalidates_without_schema_change(self):
        if os.name == 'nt':
            target, attribute = engine._WindowsOwnedProcess, 'cleanup_descendants'
        else:
            target, attribute = engine, '_cleanup_posix_descendants'
        with patch.object(target, attribute, return_value=(True, False)):
            report = audit_resume('tests.fixtures.rng_only:make', steps=2, split=1)
        self.assertEqual(report['status'], 'INVALID', report)
        self.assertEqual(report['error']['reason'], 'cleanup_unverified')
        self.assertEqual(set(report), {'schema_version', 'status', 'configuration',
                         'environment', 'control', 'workers', 'first_divergence',
                         'comparisons', 'checkpoint', 'coverage', 'error'})


if __name__ == '__main__':
    unittest.main()
