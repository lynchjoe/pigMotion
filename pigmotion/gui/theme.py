"""Central light/dark theme: token dict -> QPalette + stylesheet; custom widgets read tokens at paint time."""
from __future__ import annotations

import weakref

from PySide6.QtCore import QObject, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication, QWidget

__all__ = ["TOKENS", "OVERLAY", "ThemeManager", "manager", "tokens", "color", "ui_font", "mono_font"]

TOKENS: dict[str, dict[str, str]] = {
    "light": dict(
        bg="#F3F4F6", surface="#FFFFFF", surface_alt="#EBEDF0", border="#D5D9E0", border_strong="#B9BFC9",
        text="#1A1D23", muted="#555D6B", faint="#6B7280",
        accent="#0B7A83", accent_hover="#096770", accent_soft="#D3ECEE", on_accent="#FFFFFF",
        danger="#B4321E", warning="#9A6700", success="#1E7F3C",
        viewer_bg="#121418", track_bg="#E2E5EA", shade="#F3F4F6", shade_alpha="190",
        plot_bg="#FFFFFF", grid="#E7E9ED", axis="#8A919C",
        x="#D55E00", y="#9C3FA0", z="#0067A8", hidden="#6A5BA8",
    ),
    "dark": dict(
        bg="#15171B", surface="#1D2026", surface_alt="#262A31", border="#323741", border_strong="#464C58",
        text="#E7E9ED", muted="#A0A8B6", faint="#868D9A",
        accent="#2EC4CB", accent_hover="#52D3D9", accent_soft="#173C40", on_accent="#081B1D",
        danger="#F07A62", warning="#E2B04A", success="#4CC27A",
        viewer_bg="#0B0C0F", track_bg="#262A31", shade="#000000", shade_alpha="200",
        plot_bg="#1D2026", grid="#2B3038", axis="#6B7280",
        x="#F0A04B", y="#D88BD8", z="#5DB3EE", hidden="#A99BE8",
    ),
}

# Image overlays sit on ultrasound (black + bright speckle) in both themes: bright fill, dark outline.
OVERLAY = dict(mark="#3BE8EE", mark_alt="#FFD43B", hidden="#C9C0FF", outline="#000000", text="#FFFFFF", pill="#000000B4",
               strip="#1C1F25")

FONT_PX = 13


class ThemeManager(QObject):
    """mode: 'system' | 'light' | 'dark' (persisted); name: the resolved 'light' | 'dark'.

    The stylesheet is set on registered top-level windows (add_root), not on the QApplication: an app-level
    setStyleSheet re-polishes every widget alive and cost ~3x more per toggle (~70 vs ~22 ms offscreen)."""
    changed = Signal()
    aboutToChange = Signal()     # before any widget is restyled

    def __init__(self, app: QApplication):
        super().__init__(app)
        self.app = app
        self.mode = QSettings().value("theme", "system")
        if self.mode not in ("system", "light", "dark"):
            self.mode = "system"
        hints = QGuiApplication.styleHints()
        hints.colorSchemeChanged.connect(lambda *_: self.mode == "system" and self.apply())
        self.name = "light"
        self.sheet = ""
        self._roots: list[weakref.ref] = []

    def add_root(self, w: QWidget) -> None:
        """Style w and everything parented under it (dialogs, menus and tooltips included) from now on."""
        self._roots.append(weakref.ref(w))
        w.setStyleSheet(self.sheet)

    def resolve(self) -> str:
        if self.mode != "system":
            return self.mode
        return "dark" if QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark else "light"

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        QSettings().setValue("theme", mode)
        self.apply()

    def toggle(self) -> None:
        self.set_mode("light" if self.name == "dark" else "dark")

    def apply(self) -> None:
        self.name = self.resolve()
        t = TOKENS[self.name]
        self.aboutToChange.emit()
        self.app.setPalette(_palette(t))
        self.sheet = _stylesheet(t)
        live = []
        for r in self._roots:
            w = r()
            try:
                if w is not None:
                    w.setStyleSheet(self.sheet)
                    live.append(r)
            except RuntimeError:    # C++ side already deleted
                pass
        self._roots = live
        self.changed.emit()


_mgr: ThemeManager | None = None


def install(app: QApplication) -> ThemeManager:
    global _mgr
    app.setStyle("Fusion")  # palette/stylesheet render identically on every platform
    app.setFont(ui_font())
    _mgr = ThemeManager(app)
    _mgr.apply()
    return _mgr


def manager() -> ThemeManager:
    assert _mgr is not None, "theme.install(app) first"
    return _mgr


def tokens() -> dict[str, str]:
    return TOKENS[_mgr.name if _mgr else "light"]


def shade() -> QColor:
    """Wash over discarded (outside the kept slice) regions of filmstrips."""
    return color("shade", int(tokens()["shade_alpha"]))


def color(key: str, alpha: int | None = None) -> QColor:
    c = QColor(tokens().get(key) or OVERLAY[key])
    if alpha is not None:
        c.setAlpha(alpha)
    return c


def ui_font(px: int = FONT_PX, bold: bool = False) -> QFont:
    f = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    if f.family() in ("Sans Serif", ""):  # offscreen/minimal platforms: pick a real family
        fams = set(QFontDatabase.families())
        for fam in (".AppleSystemUIFont", "Helvetica Neue", "Segoe UI", "Inter", "Noto Sans", "DejaVu Sans"):
            if fam in fams:
                f = QFont(fam)
                break
    f.setPixelSize(px)
    f.setBold(bold)
    return f


def mono_font(px: int = FONT_PX) -> QFont:
    f = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    fams = set(QFontDatabase.families())
    for fam in ("SF Mono", "Menlo", "Consolas", "DejaVu Sans Mono"):
        if fam in fams:
            f = QFont(fam)
            break
    f.setPixelSize(px)
    return f


def _palette(t: dict[str, str]) -> QPalette:
    p = QPalette()
    C = QColor
    roles = {
        QPalette.Window: t["bg"], QPalette.WindowText: t["text"], QPalette.Base: t["surface"],
        QPalette.AlternateBase: t["surface_alt"], QPalette.Text: t["text"], QPalette.Button: t["surface"],
        QPalette.ButtonText: t["text"], QPalette.Highlight: t["accent"], QPalette.HighlightedText: t["on_accent"],
        QPalette.ToolTipBase: t["surface"], QPalette.ToolTipText: t["text"], QPalette.PlaceholderText: t["faint"],
        QPalette.Link: t["accent"], QPalette.BrightText: t["danger"],
        QPalette.Light: t["surface"], QPalette.Midlight: t["surface_alt"], QPalette.Mid: t["border"],
        QPalette.Dark: t["border_strong"], QPalette.Shadow: "#000000",
    }
    for role, hexv in roles.items():
        p.setColor(QPalette.All, role, C(hexv))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, C(t["faint"]))
    p.setColor(QPalette.Disabled, QPalette.Base, C(t["surface_alt"]))
    return p


def _check_png(color: str) -> str:
    """Render a checkmark PNG for the checkbox indicator (stylesheets need an image URL)."""
    import tempfile
    from pathlib import Path
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPainter, QPen, QPixmap, QPolygonF
    path = Path(tempfile.gettempdir()) / f"pigmotion-check-{color.strip('#')}.png"
    if not path.exists():
        pm = QPixmap(28, 28)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(color), 4.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline(QPolygonF([QPointF(6, 14.5), QPointF(11.5, 20), QPointF(22, 8)]))
        p.end()
        pm.save(str(path))
    return path.as_posix()


def _stylesheet(t: dict[str, str]) -> str:
    return f"""
QWidget {{ color: {t['text']}; }}
QMainWindow, QDialog {{ background: {t['bg']}; }}
QToolTip {{ background: {t['surface']}; color: {t['text']}; border: 1px solid {t['border']}; padding: 4px 6px; }}
QLabel[role="h1"] {{ font-size: 20px; font-weight: 600; }}
QLabel[role="h2"] {{ font-size: 15px; font-weight: 600; }}
QLabel[role="muted"] {{ color: {t['muted']}; }}
QLabel[role="small"] {{ color: {t['muted']}; font-size: 12px; }}
QLabel[role="instruction"] {{ font-size: 14px; }}
QLabel[role="badge"] {{ background: {t['accent_soft']}; color: {t['text']}; border-radius: 9px; padding: 2px 8px; font-size: 12px; }}
QLabel[role="warn"] {{ color: {t['warning']}; }}
QLabel[role="error"] {{ color: {t['danger']}; }}
QLabel[role="ok"] {{ color: {t['success']}; }}
QLabel[role="readout"] {{ font-size: 15px; }}
QFrame[card="true"] {{ background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 8px; }}
QFrame[card="true"] QLabel {{ background: transparent; }}
QFrame[bar="true"] {{ background: {t['surface']}; border: none; border-bottom: 1px solid {t['border']}; }}
QFrame[hline="true"] {{ background: {t['border']}; border: none; max-height: 1px; min-height: 1px; }}
QPushButton {{ background: {t['surface']}; border: 1px solid {t['border_strong']}; border-radius: 6px;
               padding: 5px 12px; min-height: 18px; }}
QPushButton:hover {{ background: {t['surface_alt']}; }}
QPushButton:pressed {{ background: {t['border']}; }}
QPushButton:checked {{ background: {t['accent_soft']}; border-color: {t['accent']}; }}
QPushButton:disabled {{ color: {t['faint']}; border-color: {t['border']}; background: {t['surface']}; }}
QPushButton[accent="true"] {{ background: {t['accent']}; color: {t['on_accent']}; border: 1px solid {t['accent']}; font-weight: 600; }}
QPushButton[accent="true"]:hover {{ background: {t['accent_hover']}; border-color: {t['accent_hover']}; }}
QPushButton[accent="true"]:disabled {{ background: {t['surface_alt']}; color: {t['faint']}; border-color: {t['border']}; }}
QPushButton[big="true"] {{ padding: 9px 14px; font-size: 14px; }}
QPushButton[flat="true"] {{ background: transparent; border: none; color: {t['accent']}; padding: 2px 4px; }}
QPushButton[flat="true"]:hover {{ text-decoration: underline; }}
QPushButton[segment="left"] {{ border-top-right-radius: 0; border-bottom-right-radius: 0; }}
QPushButton[segment="right"] {{ border-top-left-radius: 0; border-bottom-left-radius: 0; margin-left: -1px; }}
QPushButton[segment="mid"] {{ border-radius: 0; margin-left: -1px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 4px; }}
QToolButton:hover {{ background: {t['surface_alt']}; border-color: {t['border']}; }}
QToolButton:pressed, QToolButton:checked {{ background: {t['accent_soft']}; border-color: {t['accent']}; }}
QToolButton:disabled {{ color: {t['faint']}; }}
QToolButton[overlay="true"] {{ background: rgba(0,0,0,150); color: white; border: 1px solid rgba(255,255,255,60); border-radius: 6px; }}
QToolButton[overlay="true"]:hover {{ background: rgba(0,0,0,200); }}
QProgressBar {{ background: {t['surface_alt']}; border: none; border-radius: 4px; text-align: center; min-height: 8px; max-height: 8px; }}
QProgressBar::chunk {{ background: {t['accent']}; border-radius: 4px; }}
QHeaderView::section {{ background: {t['surface_alt']}; color: {t['muted']}; border: none;
                       border-bottom: 1px solid {t['border']}; padding: 4px 6px; font-weight: 600; }}
QTableView, QListView {{ background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 6px;
                        gridline-color: {t['grid']}; selection-background-color: {t['accent_soft']}; selection-color: {t['text']}; }}
QTableCornerButton::section {{ background: {t['surface_alt']}; border: none; }}
QSplitter::handle {{ background: {t['bg']}; }}
QSplitter::handle:hover {{ background: {t['border']}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {t['border_strong']}; border-radius: 3px; min-height: 24px; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QMenuBar {{ background: {t['surface']}; border-bottom: 1px solid {t['border']}; }}
QMenuBar::item:selected {{ background: {t['surface_alt']}; }}
QMenu {{ background: {t['surface']}; border: 1px solid {t['border']}; padding: 4px; }}
QMenu::item {{ padding: 5px 22px 5px 22px; border-radius: 4px; }}
QMenu::item:selected {{ background: {t['accent_soft']}; color: {t['text']}; }}
QMenu::separator {{ height: 1px; background: {t['border']}; margin: 4px 6px; }}
QStatusBar {{ background: {t['surface']}; border-top: 1px solid {t['border']}; color: {t['muted']}; }}
QStatusBar QLabel {{ color: {t['muted']}; padding: 0 6px; }}
QCheckBox, QRadioButton {{ spacing: 8px; background: transparent; }}
QRadioButton::indicator {{ width: 12px; height: 12px; border: 2px solid {t['border_strong']}; border-radius: 8px; background: {t['surface']}; }}
QRadioButton::indicator:checked {{ border-color: {t['accent']};
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5, stop:0 {t['accent']}, stop:0.55 {t['accent']}, stop:0.62 {t['surface']}, stop:1 {t['surface']}); }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 2px solid {t['border_strong']}; border-radius: 4px; background: {t['surface']}; }}
QCheckBox::indicator:checked {{ border-color: {t['accent']}; background: {t['accent']}; image: url("{_check_png(t['on_accent'])}"); }}
QRadioButton::indicator:hover, QCheckBox::indicator:hover {{ border-color: {t['accent']}; }}
QScrollArea {{ background: transparent; border: none; }}
"""
