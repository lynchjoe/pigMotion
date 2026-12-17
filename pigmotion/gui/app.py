"""Application setup and entry point (`python -m pigmotion [session.json] [--demo] [--new] [--surface]`)."""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from . import theme

__all__ = ["create_app", "main", "parse_args", "launch"]


ERRORS: list[str] = []   # unexpected exceptions seen by the hook (tests assert it stays empty)


def _excepthook(etype, value, tb) -> None:
    """B3: exceptions escaping Qt slots are logged and shown instead of vanishing."""
    msg = "".join(traceback.format_exception(etype, value, tb))
    ERRORS.append(f"{etype.__name__}: {value}")
    sys.stderr.write(msg)
    app = QApplication.instance()
    if app is None or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return
    box = QMessageBox(QMessageBox.Critical, "Unexpected error",
                      f"{etype.__name__}: {value}\n\nThe session was autosaved before this action; "
                      "details are in the terminal.", QMessageBox.Ok, app.activeWindow())
    box.setDetailedText(msg)
    box.setAttribute(Qt.WA_DeleteOnClose)
    if box.parent() is None:
        theme.manager().add_root(box)
    box.open()


def create_app(argv: list[str] | None = None, org: str = "pigmotion") -> QApplication:
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv[:1])
    app.setOrganizationName(org)
    app.setApplicationName("pigMotion")
    theme.install(app)
    sys.excepthook = _excepthook
    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="pigmotion", description="Multi-angle ultrasound GUI: feature motion "
                                                               "fusion, and skin surface -> sound-speed volume")
    ap.add_argument("session", nargs="?", help="session .json to open (its workflow comes with the file)")
    ap.add_argument("--demo", action="store_true", help="load ./angular_videos at 20° spacing")
    ap.add_argument("--new", action="store_true", help="start empty instead of reopening the last session")
    ap.add_argument("--surface", action="store_true",
                    help="with --new or --demo: the surface workflow (skin surface -> sound-speed volume); "
                         "alone it means --new --surface")
    return ap.parse_args(argv)


def launch(win, args: argparse.Namespace) -> None:
    """Open what the command line asked for in win."""
    workflow = "surface" if args.surface else "motion"
    if args.demo:
        win.load_demo(Path.cwd() / "angular_videos", workflow=workflow)
    elif args.session:
        win.open_session(args.session)
    elif args.surface:
        win.new_session("surface")
    elif not args.new:
        win.restore_last_session()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    app = create_app()
    from .mainwindow import MainWindow
    win = MainWindow()
    launch(win, args)
    win.show()
    return app.exec()
