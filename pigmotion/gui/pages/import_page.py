"""Stage 1: add videos, check metadata, assign probe angles, choose the click stride."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QDoubleSpinBox, QFileDialog, QFrame,
                               QHBoxLayout, QHeaderView, QMessageBox, QRadioButton, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ...session import Session, Stage, parse_leading_number
from .. import theme
from .. import widgets
from ..controller import lost_words
from ..icons import icon
from ..widgets import ElidedLabel, NoWheelSpinBox, button, card, label, scroll_column
from .base import Page

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg"}
COLS = ["", "Video", "Angle (°)", "Frames", "FPS", "Duration", "Status"]


def _short_error(e: str) -> str:
    e = e.split(":", 1)[-1].strip() if ":" in e else e
    return (e[:38] + "…") if len(e) > 40 else (e or "cannot decode")


class ImportPage(Page):
    stage = Stage.IMPORT
    instruction_text = "Add the ultrasound videos (drag them in or use Add videos…), then check each probe angle."

    def __init__(self, ctrl, parent=None):
        super().__init__(ctrl, parent)
        self.setAcceptDrops(True)
        self._filling = False
        self.last_notice = ""
        self.angle_notice = ""
        root = QHBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(16)

        # left: list
        left = QVBoxLayout()
        left.setSpacing(10)
        bar = QHBoxLayout()
        self.add_btn = button("Add videos…", accent=True)
        self.add_btn.clicked.connect(self._add_dialog)
        self.rm_btn = button("Remove from session")
        self.rm_btn.clicked.connect(self._remove_selected)
        self.locate_btn = button("Locate…", tip="Point a missing or unreadable video at its file")
        self.locate_btn.clicked.connect(self._locate_selected)
        bar.addWidget(self.add_btn)
        bar.addWidget(self.rm_btn)
        bar.addWidget(self.locate_btn)
        bar.addStretch(1)
        self.count_lbl = label("", "muted")
        bar.addWidget(self.count_lbl)
        left.addLayout(bar)

        self.stack = QStackedWidget()
        self.drop = QFrame()
        self.drop.setObjectName("drop")
        dl = QVBoxLayout(self.drop)
        dl.addStretch(1)
        t1 = label("Drop video files here", "h1")
        t1.setAlignment(Qt.AlignCenter)
        t2 = label("or click Add videos… · files named like 020_….mp4 get their angle from the name", "muted")
        t2.setAlignment(Qt.AlignCenter)
        dl.addWidget(t1)
        dl.addWidget(t2)
        dl.addStretch(1)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(64)
        self.table.setIconSize(QSize(80, 60))
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.SelectedClicked |
                                   QAbstractItemView.EditKeyPressed)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        hh = self.table.horizontalHeader()
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hh.setSectionResizeMode(0, QHeaderView.Fixed)
        self.table.setColumnWidth(0, 96)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        for c, w in ((2, 90), (3, 70), (4, 60), (5, 84), (6, 150)):
            hh.setSectionResizeMode(c, QHeaderView.Fixed)
            self.table.setColumnWidth(c, w)
        self.table.itemChanged.connect(self._item_changed)
        self.table.cellDoubleClicked.connect(self._cell_double)
        self.table.itemSelectionChanged.connect(self._sel_changed)
        self.table.setTextElideMode(Qt.ElideMiddle)
        self.stack.addWidget(self.drop)
        self.stack.addWidget(self.table)
        left.addWidget(self.stack, 1)
        root.addLayout(left, 1)

        # right: settings
        side = QVBoxLayout()
        side.setSpacing(12)
        c, lay = card("Probe angles")
        lay.addWidget(label("Angle θ = rotation of the probe about its axial axis. "
                            "Image depth is world z in every video.", "small", wrap=True))
        self.mode_group = QButtonGroup(self)
        self.r_fixed = QRadioButton("Fixed spacing")
        self.r_file = QRadioButton("From file names")
        self.r_custom = QRadioButton("Custom (edit the Angle column)")
        for j, r in enumerate((self.r_fixed, self.r_file, self.r_custom)):
            self.mode_group.addButton(r, j)
        row = QHBoxLayout()
        row.addWidget(self.r_fixed)
        self.spacing = QDoubleSpinBox()
        self.spacing.setRange(0.1, 360)
        self.spacing.setDecimals(1)
        self.spacing.setSuffix("°")
        self.spacing.setFixedWidth(90)
        row.addWidget(self.spacing)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(self.r_file)
        lay.addWidget(self.r_custom)
        self.ref_lbl = ElidedLabel("", "small")
        lay.addWidget(self.ref_lbl)
        self.angle_warn = label("", "warn", wrap=True)
        lay.addWidget(self.angle_warn)
        self.mode_group.idClicked.connect(self._mode_clicked)
        self.spacing.setKeyboardTracking(False)   # apply on Enter / arrows, not per keystroke
        self.spacing.valueChanged.connect(self._spacing_changed)
        side.addWidget(c)

        c, lay = card("Click stride")
        self.stride_card = c              # motion workflow only
        row = QHBoxLayout()
        row.addWidget(label("Click every"))
        self.stride = NoWheelSpinBox()
        self.stride.setRange(1, 100)
        self.stride.setFixedWidth(70)
        row.addWidget(self.stride)
        row.addWidget(label("frame(s)"))
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(label("Frames in between are linearly interpolated. The last frame is always clicked. "
                            "Can be changed later at the click stage.", "small", wrap=True))
        self.stride.valueChanged.connect(self._stride_changed)
        side.addWidget(c)

        c, lay = card("Status")
        self.status_lbl = label("", wrap=True)
        lay.addWidget(self.status_lbl)
        side.addWidget(c)
        side.addStretch(1)
        sw = QWidget()
        sw.setLayout(side)
        side.setContentsMargins(0, 0, 4, 0)
        root.addWidget(scroll_column(sw, 320))
        theme.manager().changed.connect(self._style_drop)
        theme.manager().changed.connect(self._on_theme)   # C4; bound method: auto-disconnects on delete
        self._style_drop()

    def _style_drop(self) -> None:
        t = theme.tokens()
        self.drop.setStyleSheet(f"#drop {{ border: 2px dashed {t['border_strong']}; border-radius: 12px; background: {t['surface']}; }}")

    # -- refresh ----------------------------------------------------------
    def on_reset(self) -> None:
        self.refresh("reset")

    def refresh(self, tag: str) -> None:
        s = self.s
        n = len(s.videos)
        self.stack.setCurrentIndex(1 if n else 0)
        self.count_lbl.setText(f"{n} video{'s' if n != 1 else ''}" if n else "")
        self._filling = True
        self.table.setRowCount(n)
        t = theme.tokens()
        for i, v in enumerate(s.videos):
            st = self.ctrl.state(i)
            src = self.ctrl.source(i)
            th = QTableWidgetItem()
            thumbs = self.ctrl.thumbs(i)
            if thumbs:
                th.setData(Qt.DecorationRole, QPixmap.fromImage(thumbs[len(thumbs) // 3]).scaled(
                    80, 60, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            th.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(i, 0, th)
            ref = " (reference)" if i == s.reference_video_index() else ""
            self._set(i, 1, v.name + ref, tip=v.path)
            a = QTableWidgetItem(f"{v.angle_deg:g}")
            a.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable)
            a.setToolTip("Double-click to edit")
            self.table.setItem(i, 2, a)
            fc = src.frame_count if src else v.frame_count
            fps = src.fps if src else v.fps
            self._set(i, 3, f"{fc}" if fc else "–")
            self._set(i, 4, f"{fps:g}" if fps else "–")
            self._set(i, 5, f"{fc / fps:.2f} s" if fc and fps else "–")
            if st == "ready":
                txt, col = ("Ready", t["success"])
                if src.frame_count_mismatch:
                    txt, col = (f"Ready (header says {src.reported_frame_count})", t["warning"])
            elif st == "loading":
                txt, col = ("Loading…", t["muted"])
            elif st == "missing":
                txt, col = ("Missing file", t["danger"])
            else:
                e = self.ctrl.pool.entry(v.path)
                txt, col = (f"Unreadable: {_short_error(e.error if e else '')}", t["danger"])
            it = self._set(i, 6, txt)
            it.setForeground(QColor(col))
            if st in ("missing", "error"):
                e = self.ctrl.pool.entry(v.path)
                it.setIcon(icon("remove", "danger", 16))
                it.setToolTip(f"{v.path}\n{e.error if e else 'missing'}\nSelect the row, then Locate… or "
                              "Remove from session (double-click also locates)")
        self._filling = False
        self._sel_changed()
        # angle controls
        self.spacing.blockSignals(True)
        self.spacing.setValue(s.spacing_deg)
        self.spacing.blockSignals(False)
        {"fixed": self.r_fixed, "filename": self.r_file}.get(s.angle_mode, self.r_custom).setChecked(True)
        self.r_file.setEnabled(bool(s.videos) and all(parse_leading_number(v.path) is not None for v in s.videos))
        ri = s.reference_video_index()
        if ri is not None:
            self.ref_lbl.set_text(f"Reference (closest to 0°, labelled first on Orientation): {s.videos[ri].name}",
                                  s.videos[ri].path)
        self.ref_lbl.setVisible(ri is not None)
        warns = s.angle_warnings()
        self.angle_warn.setText("\n".join("⚠ " + w for w in warns))
        self.angle_warn.setVisible(bool(warns))
        self.stride.blockSignals(True)
        self.stride.setValue(s.stride)
        self.stride.blockSignals(False)
        self.stride_card.setVisible(s.workflow != "surface")
        # status
        states = [self.ctrl.state(i) for i in range(n)]
        if not n:
            msg = "No videos yet."
        elif "loading" in states:
            msg = f"Loading {states.count('loading')} of {n} videos…"
        elif any(x in ("missing", "error") for x in states):
            k = sum(x in ("missing", "error") for x in states)
            msg = f"{k} video(s) could not be opened. Double-click the row to locate the file, or remove it."
        else:
            angs = sorted(v.angle_deg for v in s.videos)
            msg = (f"All {n} videos ready · angles {angs[0]:g}°–{angs[-1]:g}°. "
                   "Next: sync the start frames.")
        self.status_lbl.setText(msg)

    def _set(self, r: int, c: int, text: str, tip: str = "") -> QTableWidgetItem:
        it = QTableWidgetItem(text)
        it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        if tip:
            it.setToolTip(tip)
        self.table.setItem(r, c, it)
        return it

    def _selected(self) -> list[int]:
        return sorted({ix.row() for ix in self.table.selectedIndexes()})

    # -- actions ----------------------------------------------------------
    def add_paths(self, paths: list[str]) -> tuple[list[int], list[str]]:
        """Add video files; returns (added indices, skipped file names)."""
        ok = [p for p in paths if Path(p).suffix.lower() in VIDEO_EXT and Path(p).is_file()]
        skipped = [Path(p).name for p in paths if p not in ok]
        added = self.s.add_videos(ok) if ok else []   # never changes existing angles (core rule)
        if added:
            self.ctrl.commit("videos")
        msg = f"Added {len(added)} video(s)" if added else ("No new videos added" if ok else "")
        if skipped:
            msg += (". " if msg else "") + f"Skipped {len(skipped)} non-video file(s): " + ", ".join(skipped[:5]) + \
                ("…" if len(skipped) > 5 else "")
        if msg:
            self.ctrl.message.emit(msg)
        self.last_notice = msg
        return added, skipped

    def _apply_angles(self, op, what: str) -> bool:
        """Explicit re-angling (spacing / filenames). Confirms first if videos with picks would move."""
        moved = self.s.angles_changed_by(op)
        if moved:
            trial = Session.from_dict(self.s.to_dict())
            op(trial)
            lines = "\n".join(f"{self.s.videos[i].name}: {self.s.videos[i].angle_deg:g}° → "
                              f"{trial.videos[i].angle_deg:g}°" for i in moved)
            self.angle_notice = lines
            if not widgets.confirm(
                    self, "Change angles of marked videos?",
                    f"{what} changes the angle of {len(moved)} video(s) that already have picks:\n\n{lines}\n\n"
                    + ("Their start frames and skin lines stay valid; only the surface geometry changes."
                       if self.s.workflow == "surface" else
                       "Their start frames and clicks stay valid; only the fusion geometry changes."),
                    "Change angles", "Keep current angles"):
                self.refresh("angles")       # put the radio / spin box back
                return False
        op(self.s)
        self.ctrl.commit("angles")
        return True

    def _add_dialog(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Add videos", "",
                                                "Videos (" + " ".join(f"*{e}" for e in sorted(VIDEO_EXT)) + ");;All files (*)")
        self.add_paths(files)

    def _remove_selected(self) -> None:
        rows = self._selected()
        if not rows:
            return
        trial = Session.from_dict(self.s.to_dict())
        lost = sum(trial.remove_video(i) for i in reversed(rows))
        names = ", ".join(self.s.videos[i].name for i in rows)
        what = lost_words(self.s, lost)
        if lost and not widgets.confirm(self, "Remove videos?",
                                        f"Remove {names} from the session? {what} "
                                        "will be discarded. The files are not touched.",
                                        f"Remove and discard {what}", "Keep"):
            return
        for i in reversed(rows):
            self.s.remove_video(i)            # the others keep their angles (core rule)
        self.ctrl.commit("videos")

    def _sel_changed(self) -> None:
        rows = self._selected()
        self.rm_btn.setEnabled(bool(rows))
        self.locate_btn.setEnabled(len(rows) == 1 and self.ctrl.state(rows[0]) in ("missing", "error"))

    def _locate_selected(self) -> None:
        rows = self._selected()
        if len(rows) == 1:
            self._cell_double(rows[0], 1)

    def _cell_double(self, r: int, c: int) -> None:
        if c != 2 and self.ctrl.state(r) in ("missing", "error"):
            f, _ = QFileDialog.getOpenFileName(self, f"Locate {self.s.videos[r].name}", "",
                                               "Videos (" + " ".join(f"*{e}" for e in sorted(VIDEO_EXT)) + ")")
            if f:
                self.ctrl.relocate(r, f)

    def _item_changed(self, it: QTableWidgetItem) -> None:
        if self._filling or it.column() != 2:
            return
        try:
            val = float(it.text().replace("°", ""))
        except ValueError:
            self.refresh("angles")
            return
        self.s.set_angle(it.row(), val)
        self.ctrl.commit("angles")

    def _mode_clicked(self, j: int) -> None:
        if j == 0:
            v = self.spacing.value()
            self._apply_angles(lambda t: t.set_fixed_spacing(v), f"Fixed spacing {v:g}°")
        elif j == 1:
            self._apply_angles(lambda t: t.apply_filename_angles(), "Taking angles from file names")
        else:
            self.s.angle_mode = "custom"
            self.ctrl.commit("angles")

    def _spacing_changed(self, v: float) -> None:
        if self.r_fixed.isChecked():
            self._apply_angles(lambda t: t.set_fixed_spacing(v), f"Fixed spacing {v:g}°")
        else:
            self.s.spacing_deg = float(v)    # only used for videos added later
            self.ctrl.commit("angles")

    def _stride_changed(self, v: int) -> None:
        self.s.set_stride(v)
        self.ctrl.commit("stride")

    # -- drag and drop ----------------------------------------------------
    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        paths = []
        for u in e.mimeData().urls():
            p = Path(u.toLocalFile())
            paths += [str(q) for q in sorted(p.iterdir())] if p.is_dir() else [str(p)]
        self.add_paths(paths)
