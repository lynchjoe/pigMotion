"""One cancellable background job at a time on a plain thread (skin tracking, surface build, export).

Signals are emitted from the worker and delivered queued in the GUI thread; each carries the token start()
returned, so a page drops what a superseded job still sends.
"""
from __future__ import annotations

import threading
import traceback

from PySide6.QtCore import QObject, Signal

__all__ = ["Job", "Runner"]


class Job:
    """Handed to the job function on the worker thread."""

    def __init__(self, runner: "Runner", token: int):
        self._runner, self.token = runner, token
        self._cancel = threading.Event()

    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def progress(self, done: int, total: int) -> None:
        self._runner.progress.emit(self.token, int(done), int(total))

    def partial(self, payload) -> None:
        self._runner.partial.emit(self.token, payload)


class Runner(QObject):
    progress = Signal(int, int, int)      # token, done, total
    partial = Signal(int, object)         # token, payload
    finished = Signal(int, object, str)   # token, the function's return value (None if it raised), error text

    def __init__(self, parent=None, name: str = "job"):
        super().__init__(parent)
        self._name = name
        self._token = 0
        self._job: Job | None = None
        self._thread: threading.Thread | None = None

    def start(self, fn) -> int:
        """Cancel the running job (not waited for here: the new thread joins it first) and run fn(job)."""
        prev_job, prev_thread = self._job, self._thread
        if prev_job is not None:
            prev_job._cancel.set()
        self._token += 1
        job = self._job = Job(self, self._token)

        def run():
            if prev_thread is not None:
                prev_thread.join()
            result, err = None, ""
            try:
                result = fn(job)
            except Exception as e:  # noqa: BLE001 - reported to the page (a source closed mid-job, bad input, ...)
                err = f"{type(e).__name__}: {e}"
                if not job.cancelled() and not isinstance(e, (ValueError, OSError)):
                    traceback.print_exc()
            try:
                self.finished.emit(job.token, result, err)
            except RuntimeError:    # the runner was deleted with its page
                pass

        self._thread = threading.Thread(target=run, name=self._name, daemon=True)
        self._thread.start()
        return job.token

    def cancel(self) -> None:
        if self._job is not None:
            self._job._cancel.set()

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def shutdown(self, timeout: float = 10.0) -> None:
        self.cancel()
        if self._thread is not None:
            self._thread.join(timeout)
