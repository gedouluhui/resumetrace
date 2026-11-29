"""Developer-facing scaffold generation and real generated-project tests."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from resumetrace.cli import main


ROOT = Path(__file__).resolve().parents[1]
GENERATED_FILES = {
    Path('experiment.py'),
    Path('requirements.txt'),
    Path('.github') / 'workflows' / 'resume.yml',
}


class InitTests(unittest.TestCase):
    def test_init_generates_minimal_editable_offline_project(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'experiment'
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(main(['init', '--output', str(output)]), 0)
            files = {path.relative_to(output) for path in output.rglob('*') if path.is_file()}
            self.assertEqual(files, GENERATED_FILES)
            source = (output / 'experiment.py').read_text(encoding='utf-8')
            self.assertIn('def make_session(config)', source)
            self.assertIn('def save(self, directory', source)
            self.assertIn('def load(self, directory', source)
            self.assertIn('break_resume', source)
            self.assertIn('torch.save', source)
            self.assertIn('weights_only=True', source)
            self.assertNotIn('requests', source)
            self.assertNotIn('torch.hub', source)
            requirements = (output / 'requirements.txt').read_text(encoding='utf-8')
            self.assertIn('resumetrace @ https://github.com/gedouluhui/resumetrace/archive/refs/tags/v0.2.3.tar.gz', requirements)
            self.assertNotIn('resumetrace>=', requirements)
            self.assertIn('torch>=2.4,<3', requirements)
            self.assertIn('numpy>=1.24,<3', requirements)
            self.assertIn(str(output), stdout.getvalue())

    def test_init_refuses_to_overwrite_existing_content(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            original = output / 'experiment.py'
            original.write_text('keep me', encoding='utf-8')
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(['init', '--output', str(output)]), 2)
            self.assertEqual(original.read_text(encoding='utf-8'), 'keep me')
            self.assertFalse((output / 'requirements.txt').exists())
            self.assertFalse((output / '.github').exists())

    def test_init_expands_home_in_output_and_reports_the_real_location(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            with patch.dict(os.environ, {'HOME': str(home), 'USERPROFILE': str(home)}):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    self.assertEqual(main(['init', '--output', '~/experiment']), 0)
            self.assertTrue((home / 'experiment/experiment.py').is_file())
            self.assertIn(str(home / 'experiment'), stdout.getvalue())

    def test_failed_generation_cleans_only_new_output_directories(self):
        from resumetrace.scaffold import init_experiment
        original_open = Path.open

        def fail_second_file(path, *args, **kwargs):
            if path.name == 'requirements.txt':
                raise OSError('simulated write failure')
            return original_open(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for existed in (False, True):
                with self.subTest(existed=existed):
                    output = root / ('existing' if existed else 'new')
                    if existed:
                        output.mkdir()
                    with patch.object(Path, 'open', new=fail_second_file):
                        with self.assertRaisesRegex(OSError, 'simulated write failure'):
                            init_experiment(output)
                    self.assertEqual(output.exists(), existed)
                    if existed:
                        self.assertEqual(list(output.iterdir()), [])

    def test_init_rejects_a_file_as_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'not-a-directory'
            output.write_text('keep me', encoding='utf-8')
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(['init', '--output', str(output)]), 2)
            self.assertEqual(output.read_text(encoding='utf-8'), 'keep me')

    def test_generated_workflow_pins_every_action_to_a_full_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'experiment'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['init', '--output', str(output)]), 0)
            workflow = (output / '.github/workflows/resume.yml').read_text(encoding='utf-8')
            uses = re.findall(r'^\s*- uses:\s*(\S+)', workflow, re.MULTILINE)
            self.assertGreaterEqual(len(uses), 3)
            for action in uses:
                self.assertRegex(action, r'^actions/[a-z-]+@[0-9a-f]{40}$')
            self.assertIn('python -m resumetrace audit experiment:make_session', workflow)
            self.assertIn("--config '{\"break_resume\":true}'", workflow)
            self.assertIn('test "$code" -eq 1', workflow)
            self.assertNotIn('actions/checkout@v', workflow)


class InitIntegrationTests(unittest.TestCase):
    def test_generated_factory_passes_and_intentional_checkpoint_corruption_drifts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'experiment'
            env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src'), 'PYTHONDONTWRITEBYTECODE': '1'}
            initialized = subprocess.run(
                [sys.executable, '-m', 'resumetrace', 'init', '--output', str(output)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(initialized.returncode, 0, initialized.stderr + initialized.stdout)
            for fault, config, expected_code, expected_status in (
                ('healthy', '{}', 0, 'PASS'),
                ('broken', '{"break_resume":true}', 1, 'DRIFT'),
            ):
                with self.subTest(fault=fault):
                    report_path = output / (fault + '.json')
                    command = [
                        sys.executable, '-m', 'resumetrace', 'audit', 'experiment:make_session',
                        '--config', config, '--steps', '4', '--split', '2',
                        '--json', str(report_path), '--html', str(output / (fault + '.html')),
                    ]
                    run = subprocess.run(command, cwd=output, env=env, capture_output=True,
                                         text=True, timeout=300)
                    self.assertEqual(run.returncode, expected_code, run.stderr + run.stdout)
                    report = json.loads(report_path.read_text(encoding='utf-8'))
                    self.assertEqual(report['status'], expected_status, report['error'])
                    self.assertEqual(report['control']['status'], 'PASS')
                    self.assertEqual(len(report['workers']), 4)
                    if fault == 'healthy':
                        self.assertIsNone(report['first_divergence'])
                    else:
                        self.assertEqual(report['first_divergence']['phase'], 'restore')
                        self.assertTrue(report['first_divergence']['paths'])
                    validated = subprocess.run(
                        [sys.executable, '-m', 'resumetrace', 'validate-report', str(report_path)],
                        cwd=output, env=env, capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(validated.returncode, 0, validated.stderr + validated.stdout)
                    self.assertIn('VALID', validated.stdout)


if __name__ == '__main__':
    unittest.main()
