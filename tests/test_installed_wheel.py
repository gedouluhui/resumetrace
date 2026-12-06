"""Exercise the built wheel outside the checkout, including pytest auto-loading."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _build_args(dist: Path) -> list[str]:
    """Build isolated unless the local backend can read PEP 639 license metadata.

    ``--no-isolation`` keeps the build offline, but it also forces the ambient
    setuptools. Anything older than 77 rejects ``license = "MIT"`` with
    "must be valid exactly by one definition", so fall back to an isolated build
    that honours ``requires = ["setuptools>=77"]``.
    """
    args = [sys.executable, '-m', 'build', '--wheel', '--outdir', str(dist)]
    try:
        import setuptools

        major, minor = (int(part) for part in setuptools.__version__.split('.')[:2])
        modern = (major, minor) >= (77, 0)
    except Exception:
        modern = False
    if modern:
        args.append('--no-isolation')
    return args


class InstalledWheelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='resumetrace-wheel-')
        cls.root = Path(cls.temporary.name)
        dist = cls.root / 'dist'
        build = subprocess.run(
            _build_args(dist),
            cwd=ROOT, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
            capture_output=True, text=True, timeout=300,
        )
        if build.returncode != 0:
            cls.temporary.cleanup()
            raise RuntimeError(build.stdout + build.stderr)
        wheels = list(dist.glob('resumetrace-*.whl'))
        if len(wheels) != 1:
            cls.temporary.cleanup()
            raise RuntimeError(f'expected one ResumeTrace wheel, found {wheels}')
        cls.target = cls.root / 'installed'
        install = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', str(cls.target),
             str(wheels[0])],
            cwd=cls.root, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
            capture_output=True, text=True, timeout=300,
        )
        if install.returncode != 0:
            cls.temporary.cleanup()
            raise RuntimeError(install.stdout + install.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_installed_plugin_verifies_all_statuses_and_attachments(self):
        project = self.root / 'project'
        project.mkdir()
        test_path = project / 'test_installed.py'
        test_path.write_text('''
from importlib.metadata import distribution
import os
from pathlib import Path
import pytest
import resumetrace


def test_wheel_and_pytest_entry_point_are_installed():
    target = Path(os.environ['RESUMETRACE_TARGET']).resolve()
    assert Path(resumetrace.__file__).resolve().is_relative_to(target)
    assert any(entry.group == 'pytest11' and entry.name == 'resumetrace'
               and entry.value == 'resumetrace.pytest_plugin'
               for entry in distribution('resumetrace').entry_points)


@pytest.mark.parametrize(('resumetrace', 'expected'), [
    pytest.param({'factory': 'resumetrace.demo:make_session',
                  'factory_config': {'fault': 'none'}, 'steps': 3, 'split': 1},
                 'PASS', id='pass'),
    pytest.param({'factory': 'resumetrace.demo:make_session',
                  'factory_config': {'fault': 'process-cache'}, 'steps': 3, 'split': 1},
                 'DRIFT', id='drift'),
    pytest.param({'factory': 'resumetrace.demo:make_session',
                  'factory_config': {'fault': 'unsupported'}, 'steps': 3, 'split': 1},
                 'INVALID', id='invalid'),
], indirect=['resumetrace'])
def test_installed_contract(resumetrace, expected):
    if expected == 'PASS':
        report = resumetrace.assert_pass()
    elif expected == 'DRIFT':
        report = resumetrace.assert_drift(phase='restore', step=1)
    else:
        report = resumetrace.assert_invalid(reason='callback_error')
    assert report['status'] == expected
''', encoding='utf-8')
        reports = project / 'reports'
        junit = project / 'junit.xml'
        html = project / 'pytest-report.html'
        env = {**os.environ, 'PYTHONPATH': str(self.target),
               'RESUMETRACE_TARGET': str(self.target), 'PYTHONDONTWRITEBYTECODE': '1'}
        run = subprocess.run(
            [sys.executable, '-m', 'pytest', '-q', '-p', 'no:anyio', str(test_path),
             '--resumetrace-report-dir', str(reports), '--junitxml', str(junit),
             '--html', str(html), '--self-contained-html'],
            cwd=project, env=env, capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('4 passed', run.stdout)
        self.assertNotIn('skipped', run.stdout)
        json_files = sorted(reports.glob('resumetrace-*.json'))
        html_files = sorted(reports.glob('resumetrace-*.html'))
        self.assertEqual(len(json_files), 3)
        self.assertEqual(len(html_files), 3)
        self.assertEqual(sorted(json.loads(path.read_text(encoding='utf-8'))['status']
                                for path in json_files), ['DRIFT', 'INVALID', 'PASS'])
        self.assertTrue(all('<html' in path.read_text(encoding='utf-8').lower()
                            for path in html_files))
        junit_text = junit.read_text(encoding='utf-8')
        self.assertIn('<testsuite', junit_text)
        html_text = html.read_text(encoding='utf-8')
        for path in json_files + html_files:
            self.assertIn(path.name, html_text)


if __name__ == '__main__':
    unittest.main()
