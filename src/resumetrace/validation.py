"""Validate ResumeTrace JSON evidence against the packaged report-v1 schema."""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError


class ReportValidationError(ValueError):
    """A report is not finite JSON or does not conform to schema v1."""

    def __init__(self, errors):
        self.errors = tuple(errors)
        detail = '; '.join(self.errors[:5])
        if len(self.errors) > 5:
            detail += f'; and {len(self.errors) - 5} more error(s)'
        super().__init__('invalid report: ' + detail)


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    schema = json.loads(resources.files('resumetrace').joinpath(
        'schemas').joinpath('report-v1.schema.json').read_text(encoding='utf-8'))
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as error:
        raise RuntimeError('packaged report schema is invalid') from error
    return Draft202012Validator(schema)


def _path(error: ValidationError) -> str:
    parts = [str(part).replace('~', '~0').replace('/', '~1') for part in error.absolute_path]
    return '/' + '/'.join(parts)


def validate_report(report: Any) -> Any:
    """Return the report unchanged, or raise ReportValidationError with JSON paths.

    Validation is offline and uses only the schema shipped in the installed
    package. Nonfinite numbers are rejected before JSON Schema evaluation.
    """
    try:
        json.dumps(report, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ReportValidationError(('/: report must contain only finite JSON values',)) from error
    errors = []
    for issue in _validator().iter_errors(report):
        errors.append(f'{_path(issue)}: {issue.message}')
        if len(errors) == 50:
            break
    if errors:
        raise ReportValidationError(errors)
    return report
