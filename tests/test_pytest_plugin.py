"""Real pytest-process integration for the optional ResumeTrace fixture."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FACTORY = 'resumetrace.demo:make_session'


class PytestPluginTests(unittest.TestCase):
    def run_pytest(self, source):
        with tempfile.TemporaryDirectory(prefix='resumetrace-pytest-') as directory:
            root = Path(directory)
            test_path = root / 'test_contract.py'
            test_path.write_text(source, encoding='utf-8')
            reports = root / 'reports'
            junit = root / 'junit.xml'
            html = root / 'pytest-report.html'
            env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src'),
                   'PYTHONDONTWRITEBYTECODE': '1'}
            run = subprocess.run(
                [sys.executable, '-m', 'pytest', '-p', 'no:resumetrace',
                 '-p', 'resumetrace.pytest_plugin', '-q', '-p', 'no:anyio', str(test_path),
                 '--resumetrace-report-dir', str(reports),
                 '--junitxml', str(junit), '--html', str(html), '--self-contained-html'],
                cwd=root, env=env, capture_output=True, text=True, timeout=300,
            )
            artifacts = {path.name: path.read_text(encoding='utf-8')
                         for path in reports.glob('resumetrace-*')}
            return (run, artifacts,
                    junit.read_text(encoding='utf-8') if junit.exists() else '',
                    html.read_text(encoding='utf-8') if html.exists() else '')

    def test_indirect_parameter_runs_once_and_attaches_json_and_html(self):
        source = f'''
import pytest

@pytest.mark.parametrize('resumetrace', [pytest.param({{
    'factory': {FACTORY!r}, 'factory_config': {{'fault': 'none'}},
    'steps': 3, 'split': 1,
}}, id='healthy')], indirect=True)
def test_contract(resumetrace):
    report = resumetrace.report
    assert resumetrace.run() is report
    assert resumetrace.assert_pass() is report
    assert len(report['workers']) == 4
'''
        run, artifacts, junit, html = self.run_pytest(source)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('1 passed', run.stdout)
        json_files = [name for name in artifacts if name.endswith('.json')]
        html_files = [name for name in artifacts if name.endswith('.html')]
        self.assertEqual(len(json_files), 1)
        self.assertEqual(len(html_files), 1)
        report = json.loads(artifacts[json_files[0]])
        self.assertEqual(report['status'], 'PASS')
        self.assertEqual(len(report['workers']), 4)
        self.assertIn('<html', artifacts[html_files[0]].lower())
        self.assertIn('<testsuite', junit)
        self.assertIn(json_files[0], html)
        self.assertIn(html_files[0], html)

    def test_unexpected_drift_fails_with_first_divergence_evidence(self):
        source = f'''
import pytest

@pytest.mark.parametrize('resumetrace', [{{
    'factory': {FACTORY!r}, 'factory_config': {{'fault': 'process-cache'}},
    'steps': 3, 'split': 1,
}}], indirect=True)
def test_contract(resumetrace):
    resumetrace.assert_pass()
'''
        run, artifacts, junit, _ = self.run_pytest(source)
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn('1 failed', run.stdout)
        self.assertNotIn('skipped', run.stdout)
        self.assertIn('first_divergence', run.stdout)
        report = json.loads(next(artifacts[name] for name in artifacts if name.endswith('.json')))
        self.assertEqual(report['status'], 'DRIFT')
        self.assertTrue(report['first_divergence']['paths'])
        self.assertIn('<testsuite', junit)

    def test_expected_invalid_is_asserted_and_unexpected_invalid_fails_not_skips(self):
        source = f'''
import pytest

@pytest.mark.parametrize(('resumetrace', 'expected'), [
    ({{'factory': {FACTORY!r}, 'factory_config': {{'fault': 'unsupported'}},
      'steps': 3, 'split': 1}}, 'INVALID'),
], indirect=['resumetrace'])
def test_expected_invalid(resumetrace, expected):
    report = resumetrace.assert_invalid(reason='callback_error')
    assert report['status'] == expected
    assert report['error']['reason'] == 'callback_error'

@pytest.mark.parametrize('resumetrace', [{{
    'factory': {FACTORY!r}, 'factory_config': {{'fault': 'unsupported'}},
    'steps': 3, 'split': 1,
}}], indirect=True)
def test_unexpected_invalid(resumetrace):
    resumetrace.assert_pass()
'''
        run, artifacts, _, _ = self.run_pytest(source)
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn('1 failed', run.stdout)
        self.assertIn('1 passed', run.stdout)
        self.assertNotIn('skipped', run.stdout)
        self.assertIn('INVALID', run.stdout)
        self.assertIn('callback_error', run.stdout)
        statuses = [json.loads(text)['status'] for name, text in artifacts.items()
                    if name.endswith('.json')]
        self.assertEqual(statuses, ['INVALID', 'INVALID'])

    def test_drift_assertion_checks_the_measured_boundary(self):
        source = f'''
import pytest

@pytest.mark.parametrize('resumetrace', [{{
    'factory': {FACTORY!r}, 'factory_config': {{'fault': 'process-cache'}},
    'steps': 3, 'split': 1,
}}], indirect=True)
def test_contract(resumetrace):
    report = resumetrace.assert_drift(phase='restore', step=1)
    assert report['first_divergence']['paths']
'''
        run, _, _, _ = self.run_pytest(source)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('1 passed', run.stdout)


if __name__ == '__main__':
    unittest.main()
