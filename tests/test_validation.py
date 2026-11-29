"""Public JSON Schema validation API and command-line boundary tests."""
import contextlib
import copy
from importlib import resources
import io
import json
from pathlib import Path
import tempfile
import unittest

from jsonschema import Draft202012Validator

from resumetrace.cli import main
from tests.test_report import sample_report


class ReportValidationTests(unittest.TestCase):
    def test_api_accepts_valid_schema_v1_report(self):
        from resumetrace import validate_report
        report = sample_report()
        self.assertIs(validate_report(report), report)

    def test_packaged_schema_is_valid_draft_2020_12(self):
        schema = json.loads(resources.files('resumetrace').joinpath(
            'schemas', 'report-v1.schema.json').read_text(encoding='utf-8'))
        Draft202012Validator.check_schema(schema)
        self.assertEqual(schema['$schema'], 'https://json-schema.org/draft/2020-12/schema')
        self.assertEqual(schema['properties']['schema_version']['const'], 1)

    def test_api_rejects_structurally_corrupt_reports(self):
        from resumetrace import ReportValidationError, validate_report

        def missing_comparisons(report):
            report.pop('comparisons')

        mutations = {
            'unsupported schema': lambda report: report.update(schema_version=2),
            'unknown status': lambda report: report.update(status='MAYBE'),
            'missing section': missing_comparisons,
            'boolean step count': lambda report: report['configuration'].update(steps=True),
            'unexpected top-level field': lambda report: report.update(unexpected=True),
            'unexpected configuration field': lambda report: report['configuration'].update(unexpected=True),
            'unexpected error field': lambda report: report.update(
                status='INVALID', error={'stage': 'resume', 'type': 'ValueError',
                                         'reason': 'callback_error', 'unexpected': True}),
            'malformed checkpoint digest': lambda report: report['checkpoint']['files'][0].update(sha256='bad'),
            'non-boolean match': lambda report: report['comparisons'][0].update(matched='false'),
            'invalid inspection policy': lambda report: report['coverage'].update(
                inspection={'mode': 'torch', 'gradient_policy': 'magic', 'declared_state': True}),
            'unexpected worker field': lambda report: report['workers'][0].update(unexpected=True),
            'drift with an error': lambda report: report.update(error={'stage': 'resume'}),
            'malformed divergence': lambda report: report.update(first_divergence={'phase': 'restore'}),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                report = copy.deepcopy(sample_report())
                mutate(report)
                with self.assertRaises(ReportValidationError) as raised:
                    validate_report(report)
                self.assertTrue(raised.exception.errors)
                self.assertIn('/', raised.exception.errors[0])

    def test_api_rejects_nonfinite_json_numbers(self):
        from resumetrace import ReportValidationError, validate_report
        report = sample_report()
        report['comparisons'][1]['reference_metrics']['loss'] = float('nan')
        with self.assertRaises(ReportValidationError):
            validate_report(report)

    def test_cli_validates_valid_and_invalid_files_with_clear_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            valid = Path(directory) / 'valid.json'
            valid.write_text(json.dumps(sample_report()), encoding='utf-8')
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(main(['validate-report', str(valid)]), 0)
            self.assertIn('VALID', stdout.getvalue())

            invalid = Path(directory) / 'invalid.json'
            report = sample_report()
            report['status'] = 'PASS'
            report['first_divergence'] = {'phase': 'restore', 'step': 4, 'paths': ['optimizer/state']}
            invalid.write_text(json.dumps(report), encoding='utf-8')
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(main(['validate-report', str(invalid)]), 2)
            self.assertIn('ResumeTrace:', stderr.getvalue())
            self.assertIn('first_divergence', stderr.getvalue())

            for text in ('{broken', '{"schema_version":1,"schema_version":1}',
                         json.dumps(sample_report()).replace('0.4', 'NaN')):
                with self.subTest(text=text):
                    malformed = Path(directory) / 'malformed.json'
                    malformed.write_text(text, encoding='utf-8')
                    with contextlib.redirect_stderr(io.StringIO()):
                        self.assertEqual(main(['validate-report', str(malformed)]), 2)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(['validate-report', str(Path(directory) / 'missing.json')]), 2)


if __name__ == '__main__':
    unittest.main()
