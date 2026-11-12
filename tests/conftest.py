"""Shared offscreen Qt fixtures for the GUI tests (isolated settings and app-data)."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def app(tmp_path_factory):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings, QStandardPaths
    QStandardPaths.setTestModeEnabled(True)
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("settings")))
    from pigmotion.gui.app import create_app
    return create_app(org="pigmotion-tests")


@pytest.fixture(autouse=True)
def _no_blocking_dialogs(request, monkeypatch):
    """A modal dialog would hang offscreen forever: exec() and the static helpers fail the test instead.

    Tests that script answers patch over this (`answers` -> widgets.confirm; test_gui_review's `answer`
    -> QMessageBox.exec), since their fixtures run after this autouse one.
    """
    try:
        from PySide6.QtWidgets import QMessageBox
    except ImportError:
        yield
        return
    shown = []

    def refuse(box, *a, **k):
        text = box.text() if isinstance(box, QMessageBox) else (a[2] if len(a) > 2 else "")
        shown.append(text)
        raise AssertionError(f"modal dialog would block the test: {text!r}")
    monkeypatch.setattr(QMessageBox, "exec", refuse)
    for name in ("question", "warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: refuse(None, *a)))
    yield
    from PySide6.QtWidgets import QApplication
    if QApplication.instance() is not None:
        close_leftover_dialogs()
    assert not shown, f"modal dialog(s) were opened: {shown}"


def close_leftover_dialogs():
    """Dialogs opened with .open() outlive a test's window; close them so they can't eat keys later."""
    from PySide6.QtWidgets import QApplication, QDialog
    from pigmotion.gui.walkthrough import pump
    for t in QApplication.topLevelWidgets():
        if isinstance(t, QDialog) and t.isVisible():
            t.done(0)
    pump(10)
    assert QApplication.activeModalWidget() is None


@pytest.fixture
def win(app):
    from pigmotion.gui import app as appmod
    from pigmotion.gui.mainwindow import MainWindow
    from pigmotion.gui.walkthrough import pump
    appmod.ERRORS.clear()
    close_leftover_dialogs()
    w = MainWindow()
    w.resize(1280, 800)
    w.show()
    pump(20)
    yield w
    w.ctrl.last_save_ok = True       # never block teardown on the close prompt
    w.close()
    pump(20)
    w.deleteLater()                  # closed windows would otherwise be restyled on every theme switch
    from PySide6.QtCore import QCoreApplication, QEvent
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    close_leftover_dialogs()
    assert appmod.ERRORS == [], f"exceptions escaped Qt slots: {appmod.ERRORS}"


@pytest.fixture
def answers(monkeypatch):
    """Queue answers for widgets.confirm; records each (title, text, yes, no).

    Fails on an unexpected confirm AND (at teardown) on queued answers nobody asked for.
    """
    from pigmotion.gui import widgets
    q, log = [], []

    def fake(parent, title, text, yes, no="Cancel"):
        log.append((title, text, yes, no))
        assert q, f"unexpected confirm: {title}: {text}"
        return q.pop(0)
    monkeypatch.setattr(widgets, "confirm", fake)
    fake.queue, fake.log = q, log
    yield fake
    assert not q, f"expected confirm(s) never shown; unused answers: {q}"
