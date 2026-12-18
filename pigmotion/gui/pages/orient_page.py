"""Stage 5: name the world direction the right side of the image points along, on the reference (≈0°) video
and on the video closest to 90° (Session.right_side)."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ...session import Stage
from .. import theme
from ..imageview import ImageView
from ..plots import Compass
from ..widgets import ElidedLabel, Segmented, button, card, label, scroll_column
from .base import Page


class OrientCanvas(ImageView):
    """A frame with clickable +axis / −axis badges at the left and right image edges; on_pick(side) with the
    side clicked as the + one."""

    def __init__(self, on_pick, parent=None):
        super().__init__(parent, left_pans=False)
        self.x_positive: str | None = None      # side carrying the + badge: "left" | "right" | None (unset)
        self.axis = "x"                         # axis named on the badges
        self.enabled = True                     # False: badges greyed, clicks ignored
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
                if self.enabled:
                    self.on_pick(side)
                return
        super().mousePressEvent(e)

    def on_move(self, p, e) -> None:
        wp = self.to_widget(p)
        side = self._side_at(wp)
        if side != self._hover:
            self._hover = side
            self.setCursor(Qt.PointingHandCursor if side and self.enabled else Qt.ArrowCursor)
            self.update()

    def paint_overlay(self, p: QPainter) -> None:
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        acc = QColor(theme.OVERLAY["mark"])
        f = theme.ui_font(20, bold=True)
        fs = theme.ui_font(11)
        for side, r in self._badges().items():
            if self.x_positive is None:
                txt, filled = f"+{self.axis} ?", False
            else:
                pos = self.x_positive == side
                txt, filled = (f"+{self.axis}" if pos else f"−{self.axis}"), pos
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
            if not self.enabled:
                hint = "label the 0° image first"
            if hint:
                hr = QRectF(r.left() - 20, r.bottom() + 4, r.width() + 40, 18)
                p.setPen(QColor(0, 0, 0, 0))
                p.setBrush(QColor(0, 0, 0, 160))
                p.drawRoundedRect(hr.adjusted(10, 0, -10, 0), 9, 9)
                p.setPen(QColor("white"))
                p.drawText(hr, Qt.AlignCenter, hint)
        # arrow between badges, pointing to the + side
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
    instruction_text = ("Say where the right side of the image points: on the 0° video (+x, −x, +y or −y), then "
                        "on the video closest to 90° (the other axis). Click a badge or use the buttons. "
                        "Required before export.")

    def __init__(self, ctrl, parent=None):
        super().__init__(ctrl, parent)
        ctrl.frames.frameReady.connect(self._on_frame)
        self._want: tuple[str, int] | None = None
        self.view = 0                           # image on the canvas: 0 = reference video, 1 = the ~90° one
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)
        self.canvas = OrientCanvas(self._pick)
        root.addWidget(self.canvas, 1)
        side = QVBoxLayout()
        side.setSpacing(10)

        c, lay = card("1 · Right side of the 0° image")
        self.ref_lbl = ElidedLabel("", "small")
        lay.addWidget(self.ref_lbl)
        self.angle_warn = label("", "warn", wrap=True)
        lay.addWidget(self.angle_warn)
        row = QHBoxLayout()
        row.addWidget(label("points along"))
        self.q0 = Segmented([("+x", "+x"), ("-x", "−x"), ("+y", "+y"), ("-y", "−y")])
        self.q0.changed.connect(self.set_right_0)
        row.addWidget(self.q0)
        row.addStretch(1)
        lay.addLayout(row)
        self.state_lbl = label("", wrap=True)
        lay.addWidget(self.state_lbl)
        side.addWidget(c)

        c, lay = card("2 · Right side of the ~90° image")
        self.q1_card = c
        self.perp_lbl = ElidedLabel("", "small")
        lay.addWidget(self.perp_lbl)
        row = QHBoxLayout()
        self.q1_lead = label("points toward")
        row.addWidget(self.q1_lead)
        self.q1 = Segmented([("+", "+y"), ("-", "−y")])
        self.q1.changed.connect(self._q1_changed)
        row.addWidget(self.q1)
        row.addStretch(1)
        lay.addLayout(row)
        self.perp_note = label("", "small", wrap=True)
        lay.addWidget(self.perp_note)
        side.addWidget(c)

        row = QHBoxLayout()
        row.addWidget(label("Showing"))
        self.view_seg = Segmented([("0", "0° image"), ("1", "~90° image")])
        self.view_seg.changed.connect(lambda k: self.show_view(int(k)))
        row.addWidget(self.view_seg)
        row.addStretch(1)
        side.addLayout(row)

        c, lay = card("Image planes in x–y")
        self.compass = Compass()
        lay.addWidget(self.compass, 1)
        lay.addWidget(label("One line per video (+x right, +y up); the dot is the right side of its image. "
                            "Highlighted: the two videos labelled here.", "small", wrap=True))
        side.addWidget(c, 1)
        sw = QWidget()
        sw.setLayout(side)
        side.setContentsMargins(0, 0, 4, 0)
        root.addWidget(scroll_column(sw, 330))

    # -- answers ---------------------------------------------------------------------------------
    def _other(self) -> str:
        return "y" if self.s.ref_axis == "x" else "x"

    def set_side(self, side: str) -> None:
        """The reference image's `side` is the + direction of the current axis (question 1 by side)."""
        self.set_right_0(("+" if side == "right" else "-") + self.s.ref_axis)

    def set_right_0(self, direction: str) -> None:
        """Question 1: the right side of the 0° image points along `direction`; answer 2 is not changed
        (Session.set_right_sides)."""
        s = self.s
        if s.right_side(0) != direction:
            s.set_right_sides(direction)
            self.ctrl.commit("orient")
        self.refresh("orient")

    def set_right_perp(self, direction: str) -> None:
        """Question 2: the right side of the ~90° video's image leans toward `direction` (the other axis)."""
        s = self.s
        pi = s.perpendicular_video_index()
        if s.x_positive is None or pi is None:
            return
        a = s.videos[pi].angle_deg
        if s.right_side(a) != direction or not s.perp_labelled:      # an answer equal to flip_y's default counts
            s.set_right_sides(s.right_side(0), direction, a)
            self.ctrl.commit("orient")
        self.refresh("orient")

    def _q1_changed(self, sign: str) -> None:
        self.set_right_perp(sign + self._other())

    def _pick(self, side: str) -> None:
        """A badge was clicked: that side of the image shown is the + one."""
        if self.view == 0:
            self.set_side(side)
        else:
            self.set_right_perp(("+" if side == "right" else "-") + self._other())

    # -- display ---------------------------------------------------------------------------------
    def _video(self) -> int | None:
        """Index of the video on the canvas."""
        s = self.s
        return s.reference_video_index() if self.view == 0 else s.perpendicular_video_index()

    def show_view(self, view: int) -> None:
        if view == 1 and self.s.perpendicular_video_index() is None:
            view = 0
        self.view = view
        self._load()
        self.refresh("orient")

    def _load(self) -> None:
        s = self.s
        i = self._video()
        self._want = None
        if i is None:                           # no videos: never keep another session's picture
            self.canvas.caption = ""
            self.canvas.set_image(None)
            return
        v = s.videos[i]
        f = v.start if v.start is not None else 0
        self.canvas.caption = (f"{'Reference' if self.view == 0 else 'Closest to 90°'} {self.ctrl.angle_label(i)}"
                               f"  ·  {v.name}  ·  frame {f}")
        src = self.ctrl.source(i)
        if src is not None:
            img = self.ctrl.frames.peek(v.path, f)
            if img is not None:
                self.canvas.set_image(img)
            else:
                self.canvas.set_image(self.ctrl.thumbs(i)[f], QSize(src.width, src.height))
                self._want = (v.path, f)
                self.ctrl.frames.request("orient", v.path, f)

    def enter(self) -> None:
        if self.view == 1 and self.s.perpendicular_video_index() is None:
            self.view = 0
        self._load()
        self.refresh("enter")

    def on_reset(self) -> None:
        self.view = 0

    def _on_frame(self, ch: str, path: str, frame: int, img: QImage) -> None:
        if ch == "orient" and self._want == (path, frame):
            self.canvas.set_image(img)

    def refresh(self, tag: str) -> None:
        s = self.s
        ri, pi = s.reference_video_index(), s.perpendicular_video_index()
        if tag in ("videos", "angles", "start", "info"):    # the video shown, or its frame, may have changed
            if self.view == 1 and pi is None:
                self.view = 0
            self._load()
        other = self._other()
        r0 = s.right_side(0)
        pa = s.videos[pi].angle_deg if pi is not None else None
        rp = s.right_side(pa) if pa is not None and s.perp_labelled else None     # None: not answered

        cv = self.canvas
        if self.view == 0:
            cv.axis, cv.x_positive, cv.enabled = s.ref_axis, s.x_positive, True
        else:
            cv.axis, cv.enabled = other, r0 is not None
            cv.x_positive = None if rp is None else ("right" if rp[0] == "+" else "left")
        cv.update()

        self.q0.set_value(r0)
        if ri is not None:
            a = s.videos[ri].angle_deg
            self.ref_lbl.set_text(f"Reference ({a:g}°): {s.videos[ri].name}", s.videos[ri].path)
        warns = s.angle_warnings()
        self.angle_warn.setText("\n".join("⚠ " + w for w in warns))
        self.angle_warn.setVisible(bool(warns))
        if r0 is None:
            self.state_lbl.setProperty("role", "warn")
            self.state_lbl.setText("Not set yet: required before export.")
        elif not s.orientation_complete():
            self.state_lbl.setProperty("role", "warn")
            self.state_lbl.setText("Question 2 is not answered yet: required before export.")
        else:
            self.state_lbl.setProperty("role", "ok")
            self.state_lbl.setText(f"{_cap(s.orientation_text())}.")
        self.state_lbl.style().unpolish(self.state_lbl)
        self.state_lbl.style().polish(self.state_lbl)

        for k, sign in (("+", "+"), ("-", "−")):
            self.q1.buttons[k].setText(sign + other)
            self.q1.buttons[k].setEnabled(r0 is not None and pi is not None)
        self.q1.set_value(None if rp is None else rp[0])
        if pi is None:
            self.perp_lbl.set_text("No video away from 0°", "")
            self.perp_note.setText(f"Every video lies along the 0° image, so nothing is measured along {other}: "
                                   "this question does not apply.")
        else:
            v = s.videos[pi]
            self.perp_lbl.set_text(f"Closest to 90° ({pa:g}°): {v.name}", v.path)
            exact = abs(abs(pa % 180) - 90) < 1e-9
            self.perp_note.setText(
                ("Answer question 1 first. " if r0 is None else "")
                + ("" if exact else f"At {pa:g}° the image is not exactly along {other}: pick the side of {other} "
                                    "its right side leans toward. ")
                + "This fixes which way the image turns as the probe angle increases.")
        self.view_seg.buttons["0"].setText(f"{s.videos[ri].angle_deg:g}° image" if ri is not None else "0° image")
        self.view_seg.buttons["1"].setText(f"{pa:g}° image" if pa is not None else "~90° image")
        self.view_seg.buttons["1"].setEnabled(pi is not None)
        self.view_seg.set_value(str(self.view))
        self.compass.set_data([v.angle_deg for v in s.videos], s.flip_y, ri, s.ref_axis, s.x_sign, pi)


def _cap(text: str | None) -> str | None:
    return text[0].upper() + text[1:] if text else text
