from __future__ import annotations

from PySide6.QtWidgets import QWidget

from ...session import Stage
from ..controller import SessionController


class Page(QWidget):
    """One wizard stage. MainWindow calls enter()/leave(), refresh(tag) on session changes,
    and shortcut(name) for window-level keys (returns True if handled)."""
    stage: Stage = Stage.IMPORT
    instruction_text = ""

    def __init__(self, ctrl: SessionController, parent=None):
        super().__init__(parent)
        self.ctrl = ctrl
        ctrl.changed.connect(self._maybe_refresh)
        ctrl.reset.connect(self.on_reset)
        ctrl.videoState.connect(lambda i: self._maybe_refresh("info"))

    @property
    def s(self):
        return self.ctrl.session

    def instruction(self) -> str:
        return self.instruction_text

    def enter(self) -> None:
        self.refresh("enter")

    def leave(self) -> None:
        pass

    def refresh(self, tag: str) -> None:
        pass

    def on_reset(self) -> None:
        pass

    def shutdown(self) -> None:
        """Window closing: stop worker threads (before the videos are closed)."""

    def _on_theme(self) -> None:
        if self.isVisible():
            self.refresh("theme")

    def shortcut(self, name: str) -> bool:
        return False

    def _maybe_refresh(self, tag: str) -> None:
        if self.isVisible():
            self.refresh(tag)
