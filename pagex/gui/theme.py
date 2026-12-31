"""PageX visual system - calm cloud-blue light theme, deep navy dark theme.

The design is deliberately minimal and typographic: a flat cloud-tinted
canvas, white surfaces, hairline borders, one confident blue accent and
generous spacing.  No decorative gradients or rainbow iconography; hierarchy
comes from weight, size and whitespace (Perplexity-style focus).

Tokens:
* 70% neutral surfaces (cloud/white/navy), 20% ink, 10% cloud blue accent
* 8 px spacing rhythm; radii 8-20 px
"""
from __future__ import annotations

from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication

# -- accent (the 10%) -------------------------------------------------------
ACCENT = "#2563EB"           # light-mode primary (cloud blue)
ACCENT_HOVER = "#1D4ED8"
ACCENT_DARK = "#6AA9FF"      # dark-mode primary (soft sky blue)
ACCENT_DARK_HOVER = "#86BBFF"
ACCENT_SOFT = "#EAF3FE"
ACCENT_SOFT_DARK = "#132A47"

# -- light neutrals (cloud-tinted paper) ------------------------------------
LIGHT_BG = "#F7FAFE"
LIGHT_BG_SOFT = "#F1F6FC"
LIGHT_SIDEBAR = "#EEF5FC"
LIGHT_BORDER = "#DFE9F4"
LIGHT_BORDER_STRONG = "#C6D8EB"
LIGHT_INK = "#0B1B2D"
LIGHT_MUTED = "#5E738A"
LIGHT_SURFACE = "#FFFFFF"
LIGHT_ELEVATED = "#F4F9FF"

# -- dark neutrals (deep navy) ----------------------------------------------
DARK_BG = "#08111F"
DARK_BG_SOFT = "#0B1626"
DARK_SIDEBAR = "#0A1423"
DARK_BORDER = "#1B2E47"
DARK_BORDER_STRONG = "#294361"
DARK_INK = "#EAF3FD"
DARK_MUTED = "#8AA2BE"
DARK_SURFACE = "#0F1B2D"
DARK_ELEVATED = "#14243B"

SUCCESS = "#0F9D6E"
SUCCESS_DARK = "#4ADE9B"
WARNING = "#C2740C"
WARNING_DARK = "#FBBF5A"
DANGER = "#D14343"
DANGER_DARK = "#F87171"

THEMES = ("light", "dark", "system")


# ---------------------------------------------------------------------------
# token helpers used by widgets that build inline HTML / paint
# ---------------------------------------------------------------------------
def current_theme_name(app: QApplication | None = None) -> str:
    app = app or QApplication.instance()
    if app is None:
        return "light"
    return str(app.property("pagexTheme") or "light")


def is_dark(app: QApplication | None = None) -> bool:
    return current_theme_name(app) == "dark"


def accent(app: QApplication | None = None) -> str:
    return ACCENT_DARK if is_dark(app) else ACCENT


def accent_soft(app: QApplication | None = None) -> str:
    return ACCENT_SOFT_DARK if is_dark(app) else ACCENT_SOFT


def ink(app: QApplication | None = None) -> str:
    return DARK_INK if is_dark(app) else LIGHT_INK


def muted(app: QApplication | None = None) -> str:
    return DARK_MUTED if is_dark(app) else LIGHT_MUTED


def surface(app: QApplication | None = None) -> str:
    return DARK_SURFACE if is_dark(app) else LIGHT_SURFACE


def elevated(app: QApplication | None = None) -> str:
    return DARK_ELEVATED if is_dark(app) else LIGHT_ELEVATED


def border(app: QApplication | None = None) -> str:
    return DARK_BORDER if is_dark(app) else LIGHT_BORDER


def border_strong(app: QApplication | None = None) -> str:
    return DARK_BORDER_STRONG if is_dark(app) else LIGHT_BORDER_STRONG


def sidebar_bg(app: QApplication | None = None) -> str:
    return DARK_SIDEBAR if is_dark(app) else LIGHT_SIDEBAR


def canvas_soft(app: QApplication | None = None) -> str:
    return DARK_BG_SOFT if is_dark(app) else LIGHT_BG_SOFT


def success(app: QApplication | None = None) -> str:
    return SUCCESS_DARK if is_dark(app) else SUCCESS


def danger(app: QApplication | None = None) -> str:
    return DANGER_DARK if is_dark(app) else DANGER


def _base_palette(light: bool) -> QPalette:
    pal = QPalette()
    if light:
        pal.setColor(QPalette.ColorRole.Window, QColor(LIGHT_BG))
        pal.setColor(QPalette.ColorRole.WindowText, QColor(LIGHT_INK))
        pal.setColor(QPalette.ColorRole.Base, QColor(LIGHT_SURFACE))
        pal.setColor(QPalette.ColorRole.AlternateBase, QColor(LIGHT_ELEVATED))
        pal.setColor(QPalette.ColorRole.Text, QColor(LIGHT_INK))
        pal.setColor(QPalette.ColorRole.Button, QColor(LIGHT_SURFACE))
        pal.setColor(QPalette.ColorRole.ButtonText, QColor(LIGHT_INK))
        pal.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
        pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
        pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(LIGHT_INK))
        pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#ffffff"))
        pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(LIGHT_MUTED))
    else:
        pal.setColor(QPalette.ColorRole.Window, QColor(DARK_BG))
        pal.setColor(QPalette.ColorRole.WindowText, QColor(DARK_INK))
        pal.setColor(QPalette.ColorRole.Base, QColor(DARK_SURFACE))
        pal.setColor(QPalette.ColorRole.AlternateBase, QColor(DARK_ELEVATED))
        pal.setColor(QPalette.ColorRole.Text, QColor(DARK_INK))
        pal.setColor(QPalette.ColorRole.Button, QColor(DARK_SURFACE))
        pal.setColor(QPalette.ColorRole.ButtonText, QColor(DARK_INK))
        pal.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT_DARK))
        pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#07111F"))
        pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(DARK_INK))
        pal.setColor(QPalette.ColorRole.ToolTipText, QColor(DARK_BG))
        pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(DARK_MUTED))
    return pal


def _qss(light: bool) -> str:
    bg = LIGHT_BG if light else DARK_BG
    bg_soft = LIGHT_BG_SOFT if light else DARK_BG_SOFT
    sidebar = LIGHT_SIDEBAR if light else DARK_SIDEBAR
    surface_ = LIGHT_SURFACE if light else DARK_SURFACE
    elevated_ = LIGHT_ELEVATED if light else DARK_ELEVATED
    border_ = LIGHT_BORDER if light else DARK_BORDER
    border_strong = LIGHT_BORDER_STRONG if light else DARK_BORDER_STRONG
    ink_ = LIGHT_INK if light else DARK_INK
    muted_ = LIGHT_MUTED if light else DARK_MUTED
    accent_ = ACCENT if light else ACCENT_DARK
    accent_hover = ACCENT_HOVER if light else ACCENT_DARK_HOVER
    accent_soft = ACCENT_SOFT if light else ACCENT_SOFT_DARK
    success_ = SUCCESS if light else SUCCESS_DARK
    warning_ = WARNING if light else WARNING_DARK
    danger_ = DANGER if light else DANGER_DARK
    selection_text = "#ffffff" if light else "#07111F"
    selection_bg = ACCENT if light else ACCENT_DARK
    thumb_bg = "#F3F8FD" if light else "#14243B"
    return f"""
* {{ outline: none; }}
QWidget {{ font-family: "Lato", "Inter", "Segoe UI", "DejaVu Sans", sans-serif;
           font-size: 14px; color: {ink_}; }}
QMainWindow, QDialog {{ background: {bg}; }}
QWidget#root {{ background: {bg}; }}

/* -- sidebar ----------------------------------------------------------- */
QFrame#sidebar {{ background: {sidebar}; border: none;
                  border-right: 1px solid {border_}; }}
QLabel#brand {{ font-size: 20px; font-weight: 800; color: {ink_};
               letter-spacing: -0.4px; }}
QLabel#brandMark {{ background: {accent_}; color: {selection_text};
                   border-radius: 9px; font-weight: 800; font-size: 16px; }}
QLabel#brandSub {{ color: {muted_}; font-size: 10px; letter-spacing: 0.5px; }}
QLabel#navSection {{ color: {muted_}; font-size: 10px; font-weight: 800;
                    letter-spacing: 1.3px; padding: 4px 10px; }}
QLabel#muted, QLabel[muted="true"] {{ color: {muted_}; }}
QLabel#pageTitle {{ font-weight: 700; font-size: 15px; color: {ink_};
                   letter-spacing: -0.1px; }}
QLabel#readerTitle {{ font-weight: 800; font-size: 21px; color: {ink_};
                     letter-spacing: -0.4px; }}
QLabel#heroTitle {{ font-weight: 800; font-size: 30px; color: {ink_};
                   letter-spacing: -0.9px; }}
QLabel#chatHeroTitle {{ font-weight: 800; font-size: 34px; color: {ink_};
                        letter-spacing: -1.1px; }}
QLabel#heroKicker {{ color: {accent_}; font-size: 11px; font-weight: 800;
                    letter-spacing: 1.6px; }}
QLabel#heroSub {{ color: {muted_}; font-size: 14px; }}
QLabel#sectionTitle {{ font-weight: 800; font-size: 10px; color: {muted_};
                      letter-spacing: 1.1px; }}
QLabel#railHeading {{ font-weight: 800; font-size: 10px; color: {muted_};
                     letter-spacing: 1.2px; }}
QLabel#statValue {{ font-weight: 800; font-size: 24px; color: {ink_};
                   letter-spacing: -0.5px; }}
QLabel#statLabel {{ color: {muted_}; font-size: 10px; font-weight: 800;
                   letter-spacing: 0.9px; }}
QLabel#statusChip {{ color: {muted_}; font-size: 11px; }}
QLabel#statusChip[state="error"] {{ color: {danger_}; }}
QLabel#statusChip[state="ok"] {{ color: {muted_}; }}
QLabel#probeBox {{ color: {ink_}; background: {bg_soft}; padding: 10px;
                   border: 1px solid {border_}; border-radius: 10px; }}
QLabel#thinkingLabel {{ color: {accent_}; font-weight: 700; font-size: 12px; }}
QLabel#thinkingElapsed {{ color: {muted_}; font-size: 11px; }}
QLabel#userTag {{ color: {accent_}; font-weight: 700; font-size: 11px; }}
QLabel#errorNote {{ color: {danger_}; }}
QLabel#resultTitle {{ font-weight: 700; font-size: 14px; color: {ink_}; }}
QLabel#resultMeta {{ color: {muted_}; font-size: 11px; }}
QLabel#composerHint {{ color: {muted_}; font-size: 11px; padding-top: 2px; }}
QLabel#featurePill {{ color: {muted_}; font-size: 12px; font-weight: 600; }}
QLabel#thumbPlaceholder {{ background: {thumb_bg}; border: 1px solid {border_};
                           border-radius: 8px; color: {muted_}; }}

/* -- navigation / generic buttons ------------------------------------- */
QPushButton {{ padding: 8px 14px; border: 1px solid {border_}; border-radius: 10px;
              background: {surface_}; color: {ink_}; font-weight: 600; }}
QPushButton:hover {{ background: {elevated_}; border-color: {border_strong}; }}
QPushButton:pressed {{ background: {bg_soft}; }}
QPushButton:disabled {{ color: {muted_}; background: {bg_soft};
                       border-color: {border_}; }}
QPushButton[primary="true"] {{ background: {accent_}; border: 1px solid {accent_};
                              color: {selection_text}; font-weight: 700;
                              padding: 9px 16px; }}
QPushButton[primary="true"]:hover {{ background: {accent_hover};
                                    border-color: {accent_hover}; }}
QPushButton[primary="true"]:disabled {{ background: {border_};
                                       border-color: {border_};
                                       color: {muted_}; }}
QPushButton#navButton {{ text-align: left; padding: 9px 12px; border: none;
                        background: transparent; color: {muted_};
                        border-radius: 10px; font-weight: 600; font-size: 14px; }}
QPushButton#navButton:hover {{ background: {surface_}; color: {ink_}; }}
QPushButton#navButton:checked {{ background: {accent_soft}; color: {accent_};
                                font-weight: 700; }}
QPushButton#navButton:disabled {{ color: {muted_}; background: transparent; }}
QPushButton#iconButton {{ padding: 6px 9px; border-radius: 8px;
                         background: transparent; border: none; color: {muted_}; }}
QPushButton#iconButton:hover {{ background: {surface_}; color: {ink_}; }}
QPushButton#ghostButton {{ background: transparent; border: none; color: {muted_};
                          padding: 7px 10px; border-radius: 8px; font-weight: 600; }}
QPushButton#ghostButton:hover {{ color: {ink_}; background: {surface_}; }}
QPushButton#ghostButton:disabled {{ color: {muted_}; background: transparent;
                                   border: none; }}
QPushButton#ghostButton[danger="true"] {{ color: {danger_}; }}
QPushButton#ghostButton[danger="true"]:hover {{ background: {danger_};
                                              color: #ffffff; }}
QPushButton#ghostButton[danger="true"]:disabled {{ color: {border_strong};
                                                  background: transparent; }}
QPushButton#modeButton {{ border: none; background: transparent; color: {muted_};
                         padding: 6px 14px; border-radius: 8px; font-weight: 600;
                         font-size: 13px; }}
QPushButton#modeButton:hover {{ color: {ink_}; background: {elevated_}; }}
QPushButton#modeButton:checked {{ background: {surface_}; color: {accent_};
                                 font-weight: 700;
                                 border: 1px solid {border_}; }}
QPushButton#chip {{ border: 1px solid {border_}; background: {surface_};
                   color: {muted_}; border-radius: 18px; padding: 8px 14px;
                   font-size: 12px; font-weight: 600; }}
QPushButton#chip:hover {{ color: {accent_}; border-color: {accent_};
                         background: {accent_soft}; }}
QPushButton#actionButton {{ border: none; background: transparent;
                           color: {muted_}; border-radius: 8px;
                           padding: 5px 9px; font-size: 12px; font-weight: 600; }}
QPushButton#actionButton:hover {{ color: {ink_}; background: {elevated_}; }}
QPushButton#sendButton {{ background: {accent_}; color: {selection_text};
                         border: none; border-radius: 19px; padding: 0;
                         font-weight: 800; font-size: 18px; min-width: 38px;
                         max-width: 38px; min-height: 38px; max-height: 38px; }}
QPushButton#sendButton:hover {{ background: {accent_hover}; }}
QPushButton#sendButton:disabled {{ background: {border_}; color: {muted_}; }}
QPushButton#dangerButton {{ color: {danger_}; }}
QPushButton#dangerButton:hover {{ background: {danger_}; color: #ffffff;
                                 border-color: {danger_}; }}

/* -- surfaces / cards -------------------------------------------------- */
QFrame#card, QFrame#tableCard, QFrame#statsStrip, QFrame#resultCard,
QFrame#panel {{ background: {surface_}; border: 1px solid {border_};
               border-radius: 16px; }}
QFrame#card:hover, QFrame#resultCard:hover {{ border-color: {border_strong}; }}
QFrame#heroCard {{ background: {surface_}; border: 1px solid {border_};
                  border-radius: 18px; }}
QFrame#emptyState {{ background: transparent; border: none; }}
QFrame#statCell {{ background: transparent; border: none; }}
QFrame#activity {{ background: {surface_}; border: 1px solid {border_};
                  border-radius: 12px; }}
QFrame#composer {{ background: {surface_}; border: 1px solid {border_strong};
                  border-radius: 20px; }}
QFrame#thinkingPill {{ background: {accent_soft}; border: 1px solid {border_};
                       border-radius: 16px; }}
QFrame#separator {{ background: {border_}; max-height: 1px; }}
QFrame#pillTrack {{ background: {bg_soft}; border: 1px solid {border_};
                    border-radius: 11px; }}

/* -- text inputs ------------------------------------------------------- */
QLineEdit, QPlainTextEdit, QTextBrowser, QListWidget, QTableWidget,
QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {surface_}; color: {ink_}; border: 1px solid {border_};
    border-radius: 10px; padding: 8px;
    selection-background-color: {selection_bg}; selection-color: {selection_text};
}}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus {{
    border: 1px solid {accent_};
}}
QLineEdit#filterEdit {{ padding: 9px 14px; font-size: 13px; border-radius: 11px; }}
QComboBox#scopeCombo {{ background: transparent; border: 1px solid transparent;
                        padding: 6px 10px; color: {muted_}; font-size: 13px; }}
QComboBox#scopeCombo:hover {{ background: {surface_}; border-color: {border_};
                              color: {ink_}; }}
QPlainTextEdit#composerEdit {{ border: none; background: transparent;
                              padding: 6px 4px; font-size: 15px; }}
QPlainTextEdit#composerEdit:focus {{ border: none; }}
QLineEdit[modelState="ok"] {{ color: {success_}; }}
QLineEdit[modelState="missing"] {{ color: {danger_}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button,
QDoubleSpinBox::down-button {{ subcontrol-origin: border; width: 18px;
                               border: none; background: transparent; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-position: top right; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-position: bottom right; }}
QComboBox QAbstractItemView {{ background: {surface_}; border: 1px solid {border_};
                              selection-background-color: {accent_soft};
                              selection-color: {ink_}; }}

/* -- lists / tables ---------------------------------------------------- */
QListWidget {{ background: transparent; border: none; padding: 0; }}
QListWidget::item {{ padding: 7px 8px; border-radius: 8px; color: {ink_}; }}
QListWidget::item:hover {{ background: {elevated_}; }}
QListWidget::item:selected {{ background: {accent_soft}; color: {accent_}; }}
QListWidget#recentList {{ background: transparent; border: none; }}
QListWidget#recentList::item {{ padding: 7px 10px; color: {muted_}; font-size: 13px; }}
QListWidget#recentList::item:hover {{ background: {surface_}; color: {ink_}; }}
QListWidget#recentList::item:selected {{ background: {accent_soft}; color: {accent_}; }}
QListWidget#historyList::item {{ padding: 8px 4px; }}
QListWidget#historyList::item:hover {{ background: {elevated_}; }}
QListWidget#resultList {{ background: transparent; border: none; }}
QListWidget#resultList::item {{ background: transparent; padding: 0;
                               border-radius: 14px; }}
QListWidget#resultList::item:hover {{ background: transparent; }}
QListWidget#resultList::item:selected {{ background: transparent; }}
QListWidget#pageRail {{ background: {bg_soft}; border: 1px solid {border_};
                       border-radius: 14px; padding: 6px; }}
QListWidget#pageRail::item {{ padding: 4px; margin: 2px; border-radius: 8px; }}
QListWidget#pageRail::item:selected {{ background: {accent_soft};
                                      border: 1px solid {accent_}; }}
QListWidget#sourcesList {{ background: transparent; border: none; }}
QListWidget#sourcesList::item {{ padding: 8px 4px; }}
QListWidget#sourcesList::item:hover {{ background: {elevated_}; }}
QTableWidget {{ background: transparent; border: none;
               border-radius: 14px; gridline-color: transparent;
               alternate-background-color: transparent; }}
QTableWidget::item {{ padding: 8px 10px; border-bottom: 1px solid {border_};
                     color: {ink_}; }}
QTableWidget::item:selected {{ background: {accent_soft}; color: {ink_}; }}
QHeaderView::section {{ background: transparent; color: {muted_};
                       padding: 10px 10px; border: none;
                       border-bottom: 1px solid {border_}; font-weight: 800;
                       font-size: 10px; letter-spacing: 0.8px; }}
QTextBrowser {{ background: transparent; border: none; padding: 0; }}

/* -- tabs (dialogs / tools) -------------------------------------------- */
QTabWidget::pane {{ border: 1px solid {border_}; background: {surface_};
                   border-radius: 14px; top: -1px; }}
QTabBar::tab {{ padding: 9px 16px; background: transparent; color: {muted_};
               margin-right: 3px; border-top-left-radius: 9px;
               border-top-right-radius: 9px; font-weight: 600; border: none; }}
QTabBar::tab:selected {{ background: {surface_}; color: {ink_};
                        font-weight: 700; border: 1px solid {border_};
                        border-bottom-color: {surface_}; }}
QTabBar::tab:hover:!selected {{ color: {ink_}; background: {elevated_}; }}

/* -- scrollbars -------------------------------------------------------- */
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {border_strong}; min-height: 28px;
                              border-radius: 4px; }}
QScrollBar::handle:vertical:hover {{ background: {muted_}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {border_strong}; min-width: 28px;
                                border-radius: 4px; }}

/* -- menus / status / misc -------------------------------------------- */
QMenuBar {{ background: transparent; color: {muted_}; spacing: 1px; border: none;
           font-size: 12px; }}
QMenuBar::item {{ padding: 3px 9px; background: transparent; border-radius: 6px; }}
QMenuBar::item:selected {{ background: {elevated_}; color: {ink_}; }}
QMenu {{ background: {surface_}; color: {ink_}; border: 1px solid {border_};
        border-radius: 10px; padding: 5px; }}
QMenu::item {{ padding: 7px 24px 7px 12px; border-radius: 7px; }}
QMenu::item:selected {{ background: {accent_soft}; color: {accent_}; }}
QStatusBar {{ background: transparent; color: {muted_}; border-top: 1px solid {border_};
             font-size: 11px; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ color: {muted_}; font-size: 11px; padding: 1px 8px; }}
QProgressBar {{ border: none; border-radius: 4px; background: {border_};
               text-align: center; color: {ink_}; max-height: 6px; }}
QProgressBar::chunk {{ background: {accent_}; border-radius: 4px; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {border_}; }}
QGraphicsView {{ border: 1px solid {border_}; border-radius: 14px;
                background: {bg_soft}; }}
QDockWidget::title {{ background: {sidebar}; color: {muted_}; padding: 6px;
                     border-bottom: 1px solid {border_}; }}
QToolTip {{ background: {ink_}; color: {bg}; border: none; padding: 6px 9px;
           border-radius: 8px; }}
"""


LIGHT_QSS = _qss(True)
DARK_QSS = _qss(False)


def apply_theme(app: QApplication, mode: str) -> str:
    """Apply *mode* (light/dark). Returns the effective mode."""
    mode = (mode or "light").lower()
    if mode not in ("light", "dark"):
        mode = "light"
    app.setStyle("Fusion")
    app.setPalette(_base_palette(light=(mode == "light")))
    app.setStyleSheet(DARK_QSS if mode == "dark" else LIGHT_QSS)
    app.setProperty("pagexTheme", mode)
    try:
        from PyQt6.QtCore import QSettings
        QSettings("PageX", "PageX").setValue("theme", mode)
    except Exception:
        pass
    return mode


def saved_theme(fallback: str = "light") -> str:
    try:
        from PyQt6.QtCore import QSettings
        v = str(QSettings("PageX", "PageX").value("theme", fallback) or fallback)
        return v if v in ("light", "dark") else fallback
    except Exception:
        return fallback


def toggle_theme(app: QApplication | None = None) -> str:
    app = app or QApplication.instance()
    assert app is not None
    return apply_theme(app, "dark" if current_theme_name(app) != "dark" else "light")
