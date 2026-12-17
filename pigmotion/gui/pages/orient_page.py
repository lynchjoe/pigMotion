"""Stage 5: label +x / -x on the reference (≈0°) video and choose the y handedness."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QVBoxLayout, QWidget

from ...session import Stage
from .. import theme
from ..imageview import ImageView
from ..plots import Compass
from ..widgets import ElidedLabel, Segmented, button, card, label, scroll_column
from .base import Page


class OrientCanvas(ImageView):
    """Reference frame with clickable +x / −x badges at the left and right image edges."""

    def __init__(self, on_pick, parent=None):
        super().__init__(parent, left_pans=False)
        self.x_positive: str | None = None
        self.on_pick = on_pick
        self._hover: str | None = None

    def _badges(self) -> dict[str, QRectF]:
        s = self.image_size()
        if s.isEmpty():
            return {}
        tl, br = self.to_widget(QPointF(0, 0)), self.to_widget(QPointF(s.width(), s.height()))
        v = self.view_rect()
        cy = min(max((tl.y() + br.y()) / 2, v.top() + 40), v.bottom() - 40)
        w, h = 74, 46
        lx = min(max(tl.x() + 14, 10), self.width() / 2 - w - 10)
        rx = max(min(br.x() - 14 - w, self.width() - w - 10), self.width() / 2 + 10)
        return {"left": QRectF(lx, cy - h / 2, w, h), "right": QRectF(rx, cy - h / 2, w, h)}

    def _side_at(self, wp: QPointF) -> str | None:
        for side, r in self._badges().items():
            if r.contains(wp):
                return side
        return None

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            side = self._side_at(e.position())
            if side:
                self.on_pick(side)
                return
        super().mousePressEvent(e)

    def on_move(self, p, e) -> None:
        wp = self.to_widget(p)
        side = self._side_at(wp)
        if side != self._hover:
            self._hover = side
            self.setCursor(Qt.PointingHandCursor if side else Qt.ArrowCursor)
            self.update()

    def paint_overlay(self, p: QPainter) -> None:
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        acc = QColor(theme.OVERLAY["mark"])
        f = theme.ui_font(20, bold=True)
        fs = theme.ui_font(11)
        for side, r in self._badges().items():
            if self.x_positive is None:
                txt, filled = "+x ?", False
            else:
                pos = self.x_positive == side
                txt, filled = ("+x" if pos else "−x"), pos
            bg = QColor(acc) if filled else QColor(0, 0, 0, 190)
            if self._hover == side and not filled:
                bg = QColor(30, 30, 30, 230)
            p.setPen(QPen(QColor(0, 0, 0, 220) if filled else acc, 2))
            p.setBrush(bg)
            p.drawRoundedRect(r, 10, 10)
            p.setPen(QColor("#062326") if filled else QColor("white"))
            p.setFont(f)
            p.drawText(r, Qt.AlignCenter, txt)
            p.setFont(fs)
            hint = "click to set" if self.x_positive is None else ("" if filled else "click to swap")
            if hint:
                hr = QRectF(r.left() - 20, r.bottom() + 4, r.width() + 40, 18)
                p.setPen(QColor(0, 0, 0, 0))
                p.setBrush(QColor(0, 0, 0, 160))
                p.drawRoundedRect(hr.adjusted(10, 0, -10, 0), 9, 9)
                p.setPen(QColor("white"))
                p.drawText(hr, Qt.AlignCenter, hint)
        # arrow between badges, pointing to +x
        b = self._badges()
        if b and self.x_positive is not None:
            y = b["left"].center().y()
            x0, x1 = b["left"].right() + 12, b["right"].left() - 12
            if x1 - x0 > 80:
                tip, tail = (x1, x0) if self.x_positive == "right" else (x0, x1)
                for pen in (QPen(QColor(0, 0, 0, 170), 5), QPen(acc, 2.2, Qt.DashLine)):
                    p.setPen(pen)
                    p.drawLine(QPointF(tail, y), QPointF(tip, y))
                d = 1 if tip > tail else -1
                p.setPen(QPen(acc, 2.5))
                p.drawLine(QPointF(tip, y), QPointF(tip - d * 12, y - 8))
                p.drawLine(QPointF(tip, y), QPointF(tip - d * 12, y + 8))
        p.restore()


class OrientPage(Page):
    stage = Stage.ORIENT
    instruction_text = ("On the 0° reference video, click the badge on the side that is +x. "
                        "Then confirm the y handedness. Required before export.")

    def __init__(self, ctrl, parent=None):
        super().__init__(ctrl, parent)
        ctrl.frames.frameReady.connect(self._on_frame)
        self._want: tuple[str, int] | None = None
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)
        self.canvas = OrientCanvas(self.set_side)
        root.addWidget(self.canvas, 1)
        side = QVBoxLayout()
        side.setSpacing(10)
        c, lay = card("+x direction")
        self.ref_lbl = ElidedLabel("", "small")
        lay.addWidget(self.ref_lbl)
        self.angle_warn = label("", "warn", wrap=True)
        lay.addWidget(self.angle_warn)
        row = QHBoxLayout()
        row.addWidget(label("+x is image"))
        self.seg = Segmented([("left", "Left"), ("right", "Right")])
        self.seg.changed.connect(self.set_side)
        row.addWidget(self.seg)
        row.addStretch(1)
        lay.addLayout(row)
        self.swap_btn = button("Swap ±x")
        self.swap_btn.clicked.connect(lambda: self.set_side("left" if self.s.x_positive == "right" else "right"))
        lay.addWidget(self.swap_btn)
        self.state_lbl = label("", wrap=True)
        lay.addWidget(self.state_lbl)
        side.addWidget(c)
        c, lay = card("y handedness")
        self.flip = QCheckBox("Flip y handedness")
        self.flip.toggled.connect(self._flip)
        lay.addWidget(self.flip)
        self.flip_lbl = label("", "small", wrap=True)
        lay.addWidget(self.flip_lbl)
        side.addWidget(c)
        c, lay = card("Probe axes (seen from the transducer)")
        self.compass = Compass()
        lay.addWidget(self.compass, 1)
        lay.addWidget(label("Each line: where a video's image-right points in world x–y. Highlighted: reference.",
                            "small", wrap=True))
        side.addWidget(c, 1)
        sw = QWidget()
        sw.setLayout(side)
        side.setContentsMargins(0, 0, 4, 0)
        root.addWidget(scroll_column(sw, 330))

    def set_side(self, side: str) -> None:
        if self.s.x_positive != side:
            self.s.x_positive = side
            self.ctrl.commit("orient")
        self.refresh("orient")

    def _flip(self, on: bool) -> None:
        if self.s.flip_y != on:
            self.s.flip_y = on
            self.ctrl.commit("orient")
        self.refresh("orient")

    def enter(self) -> None:
        s = self.s
        ri = s.reference_video_index()
        if ri is None:
            return
        v = s.videos[ri]
        f = v.start if v.start is not None else 0
        self.canvas.caption = f"Reference {self.ctrl.angle_label(ri)}  ·  {v.name}  ·  frame {f}"
        src = self.ctrl.source(ri)
        if src is not None:
            img = self.ctrl.frames.peek(v.path, f)
            if img is not None:
                self.canvas.set_image(img)
            else:
                self.canvas.set_image(self.ctrl.thumbs(ri)[f], QSize(src.width, src.height))
                self._want = (v.path, f)
                self.ctrl.frames.request("orient", v.path, f)
        self.refresh("enter")

    def _on_frame(self, ch: str, path: str, frame: int, img: QImage) -> None:
        if ch == "orient" and self._want == (path, frame):
            self.canvas.set_image(img)

    def refresh(self, tag: str) -> None:
        s = self.s
        ri = s.reference_video_index()
        self.canvas.x_positive = s.x_positive
        self.canvas.update()
        self.seg.set_value(s.x_positive)
        self.swap_btn.setEnabled(s.x_positive is not None)
        if ri is not None:
            a = s.videos[ri].angle_deg
            self.ref_lbl.set_text(f"Reference ({a:g}°): {s.videos[ri].name}", s.videos[ri].path)
        warns = s.angle_warnings()
        self.angle_warn.setText("\n".join("⚠ " + w for w in warns))
        self.angle_warn.setVisible(bool(warns))
        if s.x_positive is None:
            self.state_lbl.setProperty("role", "warn")
            self.state_lbl.setText("Not set yet: required before export.")
        else:
            self.state_lbl.setProperty("role", "ok")
            self.state_lbl.setText(f"+x = image {s.x_positive} on the reference video; this sets the "
                                   f"lateral sign for every video.")
        self.state_lbl.style().unpolish(self.state_lbl)
        self.state_lbl.style().polish(self.state_lbl)
        self.flip.blockSignals(True)
        self.flip.setChecked(s.flip_y)
        self.flip.blockSignals(False)
        self.flip_lbl.setText(
            "Default: angles increase counter-clockwise seen from the transducer, looking into the tissue: axis "
            "(cos θ, sin θ). "
            "Tick if the probe turned clockwise: (cos θ, −sin θ).")
        self.compass.set_data([v.angle_deg for v in s.videos], s.flip_y, ri)
