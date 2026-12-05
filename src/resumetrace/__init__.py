"""Cold-process checkpoint continuation auditing for deterministic CPU PyTorch."""
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from .engine import audit_resume
from .torch_observer import TorchSession
from .validation import ReportValidationError, validate_report

__version__ = '0.3.0'
__all__ = ['ReportValidationError', 'TrainingSession', 'audit_resume', 'TorchSession', 'validate_report']


class TrainingSession(Protocol):
    """Trusted callbacks; observe must expose relevant state without side effects."""

    def step(self) -> Mapping[str, float]: ...

    def observe(self) -> Mapping: ...

    def save(self, directory: Path) -> None: ...

    def load(self, directory: Path) -> None: ...
