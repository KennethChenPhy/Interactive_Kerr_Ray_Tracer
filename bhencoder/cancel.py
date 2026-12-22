"""Cooperative cancellation for telescope and pixel calculations."""

from __future__ import annotations

import threading

_LOCK = threading.Lock()
_LOCAL = threading.local()
_ACTIVE: set[int] = set()
_CANCELLED: set[int] = set()


class CalculationStopped(Exception):
    """Raised when Stop cancels the calculation running on this thread."""


def begin_job(job: int) -> None:
    """Bind this thread to a client job and abort it if Stop already arrived."""
    job = int(job)
    with _LOCK:
        _ACTIVE.add(job)
    _LOCAL.job = job
    check_cancelled()


def stop_job(job: int | None = None) -> None:
    """Cancel one client job. With no id, cancel every job that is running."""
    with _LOCK:
        if job is None:
            _CANCELLED.update(_ACTIVE)
            return
        _CANCELLED.add(int(job))


def check_cancelled() -> None:
    """Abort the current thread's calculation if its job was stopped."""
    job = getattr(_LOCAL, "job", None)
    if job is None:
        return
    with _LOCK:
        stopped = int(job) in _CANCELLED
    if stopped:
        raise CalculationStopped()
