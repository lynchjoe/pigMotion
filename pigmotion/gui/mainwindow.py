"""Main window: stepper, instruction bar, stage pages, menus, autosave status, key routing."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QSettings, QSize, Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QComboBox, QFileDialog, QFrame,
                               QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QStackedWidget,
                               QToolButton, QVBoxLayout, QWidget)

from ..session import Session, Stage
from . import theme, widgets
from .controller import STAGE_TITLES, STAGES, WORKFLOW_TITLES, SessionController, anytime_stages, autosave_dir
from .icons import ThemedIcons
from .pages import (ClickPage, ImportPage, OrientPage, OriginPage, Page, ResultsPage, ScalePage, SegmentPage, SyncPage,
                    VolumePage, WidthPage)
from .widgets import Stepper, button, label

SHORTCUT_HELP = """<table cellspacing=4>
<tr><td><b>← / →</b></td><td>previous / next frame (Click: previous / next required frame)</td></tr>
<tr><td><b>Shift + ← / →</b></td><td>±10 frames</td></tr>
<tr><td><b>Home / End</b></td><td>first / last frame (Click: of the current video)</td></tr>
<tr><td><b>Shift + Home / End</b></td><td>Click: first / last required frame overall</td></tr>
<tr><td><b>Space</b></td><td>play / pause (Sync); hold + drag to pan (Click, Scale)</td></tr>
<tr><td><b>M or Enter</b></td><td>mark start / end frame</td></tr>
<tr><td><b>⌘/Ctrl + Z</b></td><td>undo click (Click) or last start/end mark (Sync, End)</td></tr>
<tr><td><b>N</b></td><td>next unlabelled frame</td></tr>
<tr><td><b>X</b></td><td>Click: feature not visible on this frame (then the next frame follows)</td></tr>
<tr><td><b>Delete</b></td><td>remove the point or not-visible mark on this frame</td></tr>
<tr><td><b>Scroll / pinch</b></td><td>zoom about the cursor; right- or middle-drag pans; double-click fits (Sync)</td></tr>
<tr><td><b>⌘/Ctrl + Shift + D</b></td><td>toggle light / dark theme</td></tr>
<tr><td colspan=2><br><b>Surface workflow · Segment</b></td></tr>
<tr><td><b>← / →, Shift, Home / End</b></td><td>previous / next slice frame (±10, first / last)</td></tr>
<tr><td><b>Space</b></td><td>play / pause through the breath with the skin line overlaid</td></tr>
<tr><td><b>N</b></td><td>next frame without a skin line</td></tr>
<tr><td><b>Delete</b></td><td>remove the selected handle (a line keeps 2)</td></tr>
<tr><td><b>⌘/Ctrl + Z</b></td><td>undo the last hand edit</td></tr>
<tr><td><b>Space (Volume)</b></td><td>play / pause the time steps</td></tr>
</table>"""

NO_REPEAT = {"mark", "space", "delete", "next_unclicked", "hide"}   # B2: holding these must not fire repeatedly
KEYMAP = {
    (Qt.Key_Left, False): "left", (Qt.Key_Right, False): "right",
    (Qt.Key_Left, True): "shift_left", (Qt.Key_Right, True): "shift_right",
    (Qt.Key_Space, False): "space", (Qt.Key_Home, False): "home", (Qt.Key_End, False): "end",
    (Qt.Key_Home, True): "shift_home", (Qt.Key_End, True): "shift_end",
    (Qt.Key_Return, False): "mark", (Qt.Key_Enter, False): "mark", (Qt.Key_M, False): "mark",
    (Qt.Key_N, False): "next_unclicked", (Qt.Key_Delete, False): "delete", (Qt.Key_Backspace, False): "delete",
    (Qt.Key_X, False): "hide",
}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("pigMotion")
        self.setMinimumSize(1024, 680)
        self.resize(1440, 900)
        self.ctrl = SessionController(self)
        self._icons = ThemedIcons()
        self._resume: Stage | None = None
        self.stages: list[Stage] = list(STAGES)       # the open session's workflow (controller.stages_for)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        head = QFrame()
        head.setProperty("bar", True)
        hl = QHBoxLayout(head)
        hl.setContentsMargins(16, 0, 10, 0)
        self.title_lbl = label("pigMotion", "h2")
        hl.addWidget(self.title_lbl)
        self.stepper = Stepper([STAGE_TITLES[s] for s in self.stages])
        self.stepper.stepClicked.connect(lambda j: self.goto(self.stages[j]))
        hl.addWidget(self.stepper, 1)
        self.theme_btn = QToolButton()
        self.theme_btn.setIconSize(QSize(20, 20))
        self.theme_btn.setFixedSize(34, 34)
        self.theme_btn.setFocusPolicy(Qt.NoFocus)
        self.theme_btn.clicked.connect(theme.manager().toggle)
        hl.addWidget(self.theme_btn)
        root.addWidget(head)

        ins = QFrame()
        ins.setProperty("bar", True)
        il = QHBoxLayout(ins)
        il.setContentsMargins(20, 8, 16, 8)
        il.setSpacing(10)
        self.flow_lbl = label("", "badge")
        self.flow_lbl.setToolTip("The open session's workflow (File → New motion / surface session)")
        il.addWidget(self.flow_lbl)
        self.step_lbl = label("", "badge")
        il.addWidget(self.step_lbl)
        self.ins_lbl = label("", "instruction", wrap=True)
        il.addWidget(self.ins_lbl, 1)
        self.back_btn = button("Back")
        self.back_btn.setFocusPolicy(Qt.NoFocus)
        self.back_btn.clicked.connect(lambda: self.step(-1))
        self.next_btn = button("Next", accent=True)
        self.next_btn.setFocusPolicy(Qt.NoFocus)
        self.next_btn.clicked.connect(lambda: self.step(1))
        self._icons.bind(self.back_btn, "prev")
        il.addWidget(self.back_btn)
        il.addWidget(self.next_btn)
        root.addWidget(ins)

        self.pages: dict[Stage, Page] = {
            Stage.IMPORT: ImportPage(self.ctrl), Stage.START: SyncPage(self.ctrl, "start"),
            Stage.END: SyncPage(self.ctrl, "end"), Stage.CLICK: ClickPage(self.ctrl),
            Stage.ORIENT: OrientPage(self.ctrl), Stage.SCALE: ScalePage(self.ctrl),
            Stage.WIDTH: WidthPage(self.ctrl), Stage.EXPORT: ResultsPage(self.ctrl),
            Stage.SEGMENT: SegmentPage(self.ctrl), Stage.ORIGIN: OriginPage(self.ctrl),
            Stage.VOLUME: VolumePage(self.ctrl),
        }
        self.stack = QStackedWidget()
        for p in self.pages.values():
            self.stack.addWidget(p)
        root.addWidget(self.stack, 1)

        self.path_lbl = QLabel("")
        self.statusBar().addPermanentWidget(self.path_lbl)
        self.pages[Stage.EXPORT].gotoStage.connect(self.goto)
        self.pages[Stage.VOLUME].gotoStage.connect(self.goto)
        self.statusBar().setSizeGripEnabled(False)

        self._build_menus()
        self.ctrl.changed.connect(self._on_changed)
        self.ctrl.videoState.connect(self._on_video_state)
        self.ctrl.reset.connect(self._on_reset)
        self.ctrl.message.connect(lambda m: self.statusBar().showMessage(m, 6000))
        self.ctrl.saveError.connect(lambda m: (self.statusBar().showMessage(m, 15000), self._update_chrome()))
        theme.manager().add_root(self)
        # every widget gets several events while restyled; an app-wide Python filter added ~25% to a toggle
        theme.manager().aboutToChange.connect(self._lift_key_filter)
        theme.manager().changed.connect(self._on_theme)
        self._key_filter = True
        QApplication.instance().installEventFilter(self)
        self._on_theme()
        self.goto(Stage.IMPORT, force=True)

    # -- menus ------------------------------------------------------------
    def _build_menus(self) -> None:
        mb = self.menuBar()
        m = mb.addMenu("&File")
        self._act(m, "New motion session", self.new_session, QKeySequence.New)
        self._act(m, "New surface session", lambda: self.new_session("surface"))
        self._act(m, "Open session…", self.open_dialog, QKeySequence.Open)
        self._act(m, "Save session as…", self.save_as_dialog, QKeySequence.SaveAs)
        m.addSeparator()
        self._act(m, "Add videos…", lambda: (self.goto(Stage.IMPORT), self.pages[Stage.IMPORT]._add_dialog()))
        self._act(m, "Open demo videos", lambda: self.load_demo(Path.cwd() / "angular_videos"))
        self._act(m, "Start demo over…", lambda: self.load_demo(Path.cwd() / "angular_videos", fresh=True))
        self._act(m, "Open surface demo", lambda: self.load_demo(Path.cwd() / "angular_videos", workflow="surface"))
        self._act(m, "Start surface demo over…",
                  lambda: self.load_demo(Path.cwd() / "angular_videos", fresh=True, workflow="surface"))
        m.addSeparator()
        self._act(m, "Quit", self.close, QKeySequence.Quit)
        m = mb.addMenu("&Edit")
        self.undo_act = self._act(m, "Undo", lambda: self.current_page().shortcut("undo"), QKeySequence.Undo)
        m = mb.addMenu("&View")
        tm = m.addMenu("Theme")
        grp = QActionGroup(self)
        self.theme_acts = {}
        for key, text in (("system", "Follow system"), ("light", "Light"), ("dark", "Dark")):
            a = QAction(text, self, checkable=True)
            a.triggered.connect(lambda _=False, k=key: theme.manager().set_mode(k))
            grp.addAction(a)
            tm.addAction(a)
            self.theme_acts[key] = a
        self._act(m, "Toggle light/dark", theme.manager().toggle, QKeySequence("Ctrl+Shift+D"))
        m = mb.addMenu("&Help")
        self._act(m, "Keyboard shortcuts", self.show_shortcuts, QKeySequence("F1"))
        self._act(m, "About pigMotion", lambda: QMessageBox.about(
            self, "pigMotion", "Motion: fuse feature clicks from ultrasound videos at several probe angles into "
                               "one 3D respiratory-motion trajectory.\n\nSurface: map the skin surface from the "
                               "same kind of videos and write a two-speed sound-speed volume for a ray tracer."))

    def _act(self, menu, text, fn, key=None) -> QAction:
        a = QAction(text, self)
        if key is not None:
            a.setShortcut(key)
        a.triggered.connect(fn)
        menu.addAction(a)
        return a

    def confirm_close_unsaved(self) -> bool:
        """B9: the last save failed; offer Save as… before closing. True = close."""
        box = QMessageBox(QMessageBox.Warning, "Session not saved",
                          f"The session could not be saved to\n{self.ctrl.path}\n\nRecent changes would be lost.",
                          QMessageBox.NoButton, self)
        save = box.addButton("Save as…", QMessageBox.AcceptRole)
        box.addButton("Close without saving", QMessageBox.DestructiveRole)
        cancel = box.addButton("Cancel", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is save:
            self.save_as_dialog()
            return self.ctrl.last_save_ok
        return box.clickedButton() is not cancel

    def resizeEvent(self, e) -> None:
        self.title_lbl.setVisible(self.width() >= 1180)   # stepper needs the room at small widths
        super().resizeEvent(e)

    def show_shortcuts(self) -> None:
        QMessageBox.information(self, "Keyboard shortcuts", SHORTCUT_HELP)

    # -- sessions -----------------------------------------------------------
    def new_session(self, workflow: str = "motion") -> None:
        self.ctrl.new_session(workflow=workflow if workflow in WORKFLOW_TITLES else "motion")

    def load_demo(self, folder: Path, fresh: bool = False, workflow: str = "motion") -> None:
        """Reopen the workflow's demo session if one exists (B4); fresh=True starts over after confirming."""
        paths = sorted(str(p) for p in Path(folder).glob("*.mp4"))
        if not paths:
            self._notify("Demo", f"No .mp4 files in {folder}")
            return
        surface = workflow == "surface"
        demo = autosave_dir() / ("demo-surface.session.json" if surface else "demo.session.json")
        over = "Start surface demo over…" if surface else "Start demo over…"
        if demo.exists() and not fresh:
            if self.open_session(demo):
                self.statusBar().showMessage(f"Reopened the demo session (File → {over} to reset)", 8000)
                return
        if fresh and demo.exists():
            try:
                old = Session.load(demo)
                n = sum(len(v.pinned) if surface else len(v.clicks) for v in old.videos) + \
                    sum(v.start is not None for v in old.videos)
            except (OSError, ValueError):
                n = 0
            what = "start frames and hand-edited skin lines" if surface else "start frames and clicks"
            if n and not widgets.confirm(self, "Start the demo over?",
                                         f"The demo session has {n} picks ({what}). "
                                         "Starting over discards them.", "Start over and discard", "Keep demo"):
                return
        self.ctrl.new_session(paths, spacing_deg=20.0, path=demo, workflow=workflow)

    def open_session(self, path: str | Path) -> bool:
        try:
            self.ctrl.open(path)
        except Exception as e:  # noqa: BLE001 - a bad file must never take the app down (B8)
            self._notify("Cannot open session", f"{path}\n\n{type(e).__name__}: {e}")
            return False
        miss = self.ctrl.session.missing_files()
        if miss:
            names = "\n".join(self.ctrl.session.videos[i].name for i in miss)
            self.statusBar().showMessage(f"{len(miss)} video file(s) not found — locate them on the Import page", 15000)
            self._notify("Missing videos", f"These videos were not found:\n\n{names}\n\nOn the Import page select each one "
                                           "and use Locate… or Remove from session. Your picks are kept.")
        return True

    def _notify(self, title: str, text: str) -> None:
        """Non-blocking warning (window-modal sheet on macOS)."""
        box = QMessageBox(QMessageBox.Warning, title, text, QMessageBox.Ok, self)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.open()

    def restore_last_session(self) -> bool:
        """Reopen QSettings' last session; a broken one is forgotten, never blocks launch (B8)."""
        last = QSettings().value("last_session", "")
        if not last or not Path(last).exists():
            return False
        if self.open_session(last):
            return True
        QSettings().setValue("last_session", "")
        self.ctrl.new_session()
        return False

    def open_dialog(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Open session", str(autosave_dir()), "Session (*.json)")
        if f:
            self.open_session(f)

    def save_as_dialog(self) -> None:
        f, _ = QFileDialog.getSaveFileName(self, "Save session as", str(Path.home() / "pigmotion.session.json"),
                                           "Session (*.session.json *.json)")
        if f:
            if not self.ctrl.save_as(f):
                self._notify("Cannot save there", f"{f} is not writable. The session keeps autosaving to\n"
                                                  f"{self.ctrl.path}")
            self._update_chrome()

    def _on_reset(self) -> None:
        self.stages = self.ctrl.stages()              # the workflow comes with the session
        self.stepper.set_titles([STAGE_TITLES[s] for s in self.stages])
        if self.ctrl.session.stage not in self.stages:
            self.ctrl.session.stage = Stage.IMPORT    # a stage of the other workflow (hand-edited file)
        self._resume = self.ctrl.session.stage
        QSettings().setValue("last_session", str(self.ctrl.path) if self.ctrl.path and self.ctrl.session.videos else "")
        self.goto(Stage.IMPORT, force=True, record=False)
        self._try_resume()

    def _try_resume(self) -> None:
        if self._resume is None or self.ctrl.pool.busy():
            return
        want, self._resume = self._resume, None
        st = self.ctrl.stage_status()
        # furthest reachable stage up to the saved one
        for s in reversed(self.stages[:self.stages.index(want) + 1]):
            if st[s][0]:
                self.goto(s)
                return

    # -- navigation ---------------------------------------------------------
    def current_page(self) -> Page:
        return self.stack.currentWidget()

    def goto(self, stage: Stage, force: bool = False, record: bool = True) -> bool:
        if stage not in self.stages:
            self.statusBar().showMessage(f"{STAGE_TITLES[stage]} is not a step of the "
                                         f"{WORKFLOW_TITLES[self.ctrl.workflow].lower()} workflow", 5000)
            return False
        if not force and not self.ctrl.stage_status()[stage][0]:
            self.statusBar().showMessage(f"{STAGE_TITLES[stage]} is locked: {self.ctrl.stage_status()[stage][2]}", 5000)
            return False
        cur = self.current_page()
        if cur is not None and cur is not self.pages[stage]:
            cur.leave()
        self.stack.setCurrentWidget(self.pages[stage])
        self.statusBar().clearMessage()   # D5: transient messages belong to the previous stage
        if record and self.ctrl.session.stage != stage:
            self.ctrl.session.stage = stage
            if self.ctrl.session.videos:
                self.ctrl.save()
        self.pages[stage].enter()
        self._update_chrome()
        return True

    def step(self, d: int) -> None:
        j = self.stages.index(self.current_page().stage) + d
        if 0 <= j < len(self.stages):
            self.goto(self.stages[j])

    def _on_changed(self, tag: str) -> None:
        self._update_chrome()

    def _on_video_state(self, i: int) -> None:
        self._update_chrome()
        self._try_resume()

    def _lift_key_filter(self) -> None:
        if self._key_filter:
            QApplication.instance().removeEventFilter(self)

    def _on_theme(self) -> None:
        if self._key_filter:
            QApplication.instance().installEventFilter(self)
        m = theme.manager()
        self._icons.set(self.theme_btn, "sun" if m.name == "dark" else "moon")
        self.theme_btn.setToolTip("Switch to light theme" if m.name == "dark" else "Switch to dark theme")
        for k, a in self.theme_acts.items():
            a.setChecked(k == m.mode)
        self._icons.set(self.back_btn, "prev")

    def _update_chrome(self) -> None:
        page = self.current_page()
        st = self.ctrl.stage_status()
        stages = self.stages
        if stages != self.ctrl.stages() or page.stage not in stages:   # between a reset and its goto(IMPORT)
            return
        j = stages.index(page.stage)
        any_time = anytime_stages(self.ctrl.workflow)
        self.stepper.set_state(j, [st[s][0] for s in stages], [st[s][1] for s in stages], [st[s][2] for s in stages],
                               [s in any_time for s in stages])
        flow = WORKFLOW_TITLES[self.ctrl.workflow]
        self.flow_lbl.setText(flow)
        self.title_lbl.setText(f"pigMotion · {flow}")
        self.setWindowTitle(f"pigMotion — {flow}: " + ("skin surface → sound-speed volume"
                                                      if self.ctrl.workflow == "surface" else "3D feature motion"))
        self.step_lbl.setText(f"Step {j + 1} of {len(stages)}")
        self.ins_lbl.setText(page.instruction())
        self.back_btn.setEnabled(j > 0)
        if j + 1 < len(stages):
            nxt = stages[j + 1]
            self.next_btn.setVisible(True)
            self.next_btn.setText(f"Next: {STAGE_TITLES[nxt]}")
            self.next_btn.setEnabled(st[nxt][0])
            self.next_btn.setToolTip("" if st[nxt][0] else f"Locked: {st[nxt][2]}")
        else:
            self.next_btn.setVisible(False)
        p = self.ctrl.path
        if p and self.ctrl.session.videos:
            ok = self.ctrl.last_save_ok
            name = self.path_lbl.fontMetrics().elidedText(p.name, Qt.ElideMiddle, 320)
            self.path_lbl.setText(("Autosaved · " if ok else "⚠ Autosave failed · ") + name)
            self.path_lbl.setStyleSheet("" if ok else f"color: {theme.tokens()['danger']};")
            self.path_lbl.setToolTip(str(p))
        else:
            self.path_lbl.setText("Autosave starts when videos are added")
            self.path_lbl.setToolTip("")
        self.undo_act.setEnabled(page.stage in (Stage.CLICK, Stage.START, Stage.END, Stage.SEGMENT))

    # -- keys ---------------------------------------------------------------
    def eventFilter(self, obj: QObject, e: QEvent) -> bool:
        if (e.type() == QEvent.KeyPress and isinstance(obj, QWidget) and obj.window() is self
                and not self._modal_open()):
            fw = QApplication.focusWidget()
            if isinstance(fw, (QLineEdit, QAbstractSpinBox, QComboBox)) or (
                    isinstance(fw, QAbstractItemView) and fw.state() == QAbstractItemView.EditingState):
                return False
            mods = e.modifiers() & ~Qt.KeypadModifier
            if mods & ~Qt.ShiftModifier:
                return False
            name = KEYMAP.get((e.key(), bool(mods & Qt.ShiftModifier)))
            if name in NO_REPEAT and e.isAutoRepeat():
                return True
            if name and self.current_page().shortcut(name):
                return True
        return super().eventFilter(obj, e)

    def _modal_open(self) -> bool:
        """A dialog is modal over this window (keys then belong to it)."""
        m = QApplication.activeModalWidget()
        return m is not None and m.isVisible() and (m.parentWidget() is None or m.parentWidget().window() is self)

    def closeEvent(self, e) -> None:
        vp = self.pages[Stage.VOLUME]
        if vp.exporting and not widgets.confirm(
                self, "Stop the export?",
                "Tensor files are still being written. Closing now stops the export and removes the tensor files "
                "written so far in this run (the .npz and .json are already complete).",
                "Stop and close", "Keep exporting"):
            e.ignore()
            return
        if self.ctrl.session.videos:
            if not self.ctrl.save() and not self.confirm_close_unsaved():
                e.ignore()
                return
            if self.ctrl.last_save_ok:
                QSettings().setValue("last_session", str(self.ctrl.path))
        for d in self.findChildren(QMessageBox):   # non-blocking notices die with the window
            d.close()
        self._key_filter = False
        QApplication.instance().removeEventFilter(self)
        for p in self.pages.values():                 # worker threads read the videos: stop them first
            p.shutdown()
        self.ctrl.shutdown()
        super().closeEvent(e)
