"""The colours and shapes of the window, for light and dark mode."""

from pathlib import Path

from PySide6.QtGui import QColor, QPalette

GAP = 10  # between two panels
RADIUS = 16  # of the corners of a panel

_Role = QPalette.ColorRole
_COLORS = {  # role: (light, dark)
    _Role.Window: ("#e4e8ec", "#111316"),  # behind the panels
    _Role.Base: ("#ffffff", "#1d2024"),  # a panel
    _Role.AlternateBase: ("#f0f2f4", "#292d32"),  # a field in a panel
    _Role.Mid: ("#d3d8de", "#343940"),  # thin lines
    _Role.Text: ("#1a1d21", "#eceef1"),
    _Role.PlaceholderText: ("#626972", "#989fa8"),  # less important text
    _Role.Accent: ("#1c7a5f", "#38a07e"),
}
_SAME = {
    _Role.WindowText: _Role.Text,
    _Role.ButtonText: _Role.Text,
    _Role.Button: _Role.AlternateBase,
    _Role.Highlight: _Role.Accent,
}

SHEET = f"""
QWidget {{ font-size: 15px; }}
QLabel {{ background: transparent; }}
#title {{ font-size: 13px; font-weight: 600; color: palette(placeholder-text); }}
#quiet {{ color: palette(placeholder-text); }}
#message {{
    background: palette(text); color: palette(base);
    border-radius: 12px; padding: 10px 16px; font-size: 13px;
}}
#close {{
    border: none; border-radius: 11px; background: transparent;
    font-size: 17px; color: palette(placeholder-text);
}}
#close:hover {{ background: palette(alternate-base); color: palette(text); }}

QLineEdit {{
    background: palette(alternate-base); color: palette(text);
    border: 1px solid transparent; border-radius: 10px; padding: 8px 10px;
    selection-background-color: palette(accent); selection-color: white;
}}
QLineEdit:focus {{ border-color: palette(accent); }}

QListWidget, QTreeWidget, QTextEdit {{
    background: transparent; border: none; outline: none; color: palette(text);
}}
QListWidget, QTreeWidget {{ margin-left: -3px; }}
QListWidget::item, QTreeWidget::item {{ border: none; border-radius: 8px; }}
QListWidget::item {{ padding: 6px 0; }}
QTreeWidget::item {{ padding: 2px 0; }}
QListWidget::item:selected {{ background: transparent; color: palette(text); }}
QListWidget::item:selected:active {{ background: palette(alternate-base); }}
QListWidget::indicator {{
    width: 18px; height: 18px; border-radius: 10px; border: 1px solid palette(placeholder-text);
}}
QListWidget::indicator:hover {{ border-color: palette(accent); }}
QListWidget::indicator:checked {{
    background: palette(accent); border-color: palette(accent);
    image: url("{Path(__file__).with_name("tick.svg").as_posix()}");
}}

QPushButton {{
    background: transparent; color: palette(placeholder-text);
    border: 1px solid palette(mid); border-radius: 10px; padding: 7px 10px; font-size: 13px;
}}
QPushButton:hover, QPushButton:focus {{
    background: palette(alternate-base); color: palette(text);
}}

*:disabled {{ color: palette(placeholder-text); }}

QScrollBar:vertical {{ background: transparent; width: 6px; margin: 0; }}
QScrollBar::handle:vertical {{ background: palette(mid); border-radius: 3px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""


def palette(dark: bool) -> QPalette:
    result = QPalette()
    for role, colors in _COLORS.items():
        result.setColor(role, QColor(colors[dark]))
    for role, source in _SAME.items():
        result.setColor(role, result.color(source))
    return result
