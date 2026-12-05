"""Optional pytest integration; imported by the ``pytest11`` entry point."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import NoReturn

import pytest

from .engine import audit_resume
from .report import write_reports


def _fail(message: str) -> NoReturn:
    """Fail the test; pytest 9's ``fail`` is not annotated ``NoReturn``."""
    pytest.fail(message, pytrace=False)
    raise AssertionError(message)  # unreachable: pytest.fail always raises


class ResumeTraceFixture:
    """Cached audit plus status assertions for one indirectly parametrized test."""

    def __init__(self, request):
        try:
            parameter = request.param
        except AttributeError:
            raise pytest.UsageError(
                "the 'resumetrace' fixture requires @pytest.mark.parametrize(..., indirect=True)"
            ) from None
        if not isinstance(parameter, Mapping):
            raise pytest.UsageError("the 'resumetrace' fixture parameter must be a mapping")
        configuration = dict(parameter)
        if 'factory' not in configuration:
            raise pytest.UsageError("the 'resumetrace' fixture parameter requires 'factory'")
        self._factory = configuration.pop('factory')
        self._configuration = configuration
        self._request = request
        self._report = None
        self._json_path = None
        self._html_path = None

    @property
    def json_path(self) -> Path | None:
        return self._json_path

    @property
    def html_path(self) -> Path | None:
        return self._html_path

    @property
    def report(self) -> dict:
        return self.run()

    def run(self) -> dict:
        """Run at most once, then write and attach both evidence formats."""
        if self._report is not None:
            return self._report
        report = audit_resume(self._factory, **self._configuration)
        configured = self._request.config.getoption('resumetrace_report_dir')
        directory = (Path(configured).expanduser().resolve() if configured
                     else self._request.getfixturevalue('tmp_path'))
        directory.mkdir(parents=True, exist_ok=True)
        identity = hashlib.sha256(self._request.node.nodeid.encode('utf-8')).hexdigest()[:16]
        self._json_path = directory / f'resumetrace-{identity}.json'
        self._html_path = directory / f'resumetrace-{identity}.html'
        write_reports(report, json_path=self._json_path, html_path=self._html_path, force=True)
        self._request.node.add_report_section(
            'call', 'ResumeTrace JSON',
            f'{self._json_path}\nstatus={report["status"]}')
        self._request.node.add_report_section(
            'call', 'ResumeTrace HTML', str(self._html_path))
        self._request.node._resumetrace_artifacts = (self._json_path, self._html_path)
        self._report = report
        return report

    def _expect_status(self, expected: str) -> dict:
        report = self.run()
        actual = report.get('status')
        if actual == expected:
            return report
        key = 'first_divergence' if actual == 'DRIFT' else 'error'
        evidence = json.dumps({key: report.get(key)}, indent=2, ensure_ascii=False, allow_nan=False)
        _fail(f'ResumeTrace expected {expected}, got {actual}:\n{evidence}')

    def assert_pass(self) -> dict:
        """Fail with the measured divergence or execution error unless PASS."""
        return self._expect_status('PASS')

    def assert_drift(self, *, phase=None, step=None, paths=None) -> dict:
        """Require DRIFT and optionally its exact first differing boundary."""
        report = self._expect_status('DRIFT')
        divergence = report.get('first_divergence')
        if not isinstance(divergence, dict) or not divergence.get('paths'):
            _fail('ResumeTrace reported DRIFT without first_divergence evidence')
        if phase is not None and divergence.get('phase') != phase:
            _fail(f'ResumeTrace drift phase: expected {phase!r}, got {divergence.get("phase")!r}')
        if step is not None and divergence.get('step') != step:
            _fail(f'ResumeTrace drift step: expected {step!r}, got {divergence.get("step")!r}')
        if paths is not None:
            expected = list(paths)
            if divergence.get('paths') != expected:
                _fail('ResumeTrace first divergence paths: expected '
                      f'{expected!r}, got {divergence.get("paths")!r}')
        return report

    def assert_invalid(self, *, reason=None, stage=None) -> dict:
        """Require INVALID and optionally its structured error reason/stage."""
        report = self._expect_status('INVALID')
        error = report.get('error')
        if not isinstance(error, dict):
            _fail('ResumeTrace reported INVALID without structured error evidence')
        if reason is not None and error.get('reason') != reason:
            _fail(f'ResumeTrace invalid reason: expected {reason!r}, got {error.get("reason")!r}')
        if stage is not None and error.get('stage') != stage:
            _fail(f'ResumeTrace invalid stage: expected {stage!r}, got {error.get("stage")!r}')
        return report


def pytest_addoption(parser):
    group = parser.getgroup('resumetrace')
    group.addoption(
        '--resumetrace-report-dir', metavar='DIR',
        help='write ResumeTrace JSON and HTML evidence here instead of pytest tmp_path',
    )


@pytest.fixture
def resumetrace(request):
    """Indirectly parametrized ResumeTrace audit and assertion helper."""
    return ResumeTraceFixture(request)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when != 'call' and not (report.when == 'setup' and report.failed):
        return
    artifacts = getattr(item, '_resumetrace_artifacts', None)
    if not artifacts or not item.config.pluginmanager.hasplugin('html'):
        return
    from pytest_html import extras
    report.extras = list(getattr(report, 'extras', [])) + [
        extras.url(path.as_uri(), name=path.name) for path in artifacts
    ]
