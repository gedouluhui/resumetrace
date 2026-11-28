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
from unittest.mock import patch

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
