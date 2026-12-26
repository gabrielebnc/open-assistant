"""How each kind of panel looks in the window."""

from datetime import date
from typing import Any

from PySide6.QtCore import QLocale, Qt, QTime, QTimer, Signal
from PySide6.QtGui import QFont, QFontMetrics, QResizeEvent, QTextBlockFormat, QTextCharFormat
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

_ID = Qt.ItemDataRole.UserRole


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


class PanelView(QWidget):
    """Shows the data of one panel. `acted` carries an action and its arguments."""

    acted = Signal(str, object)
    smallest = (2, 2)  # cells
    has_title = True

    def __init__(self) -> None:
        super().__init__()
        self._data: dict[str, Any] | None = None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

    def show_data(self, data: dict[str, Any]) -> None:
        """Redraw only for new data, so that scrolling and selecting are not disturbed."""
        if data != self._data:
            self._data = data
            self._draw(data)

    def redraw(self) -> None:
        """Use the present colours."""
        if self._data is not None:
            self._draw(self._data)

    def forget(self) -> None:
        """Draw the next data in any case, because an action of the user was not accepted."""
        self._data = None

    def _draw(self, data: dict[str, Any]) -> None:
        raise NotImplementedError


class ClockView(PanelView):
    """Uses the clock of this computer, so it is right without a connection too."""

    smallest = (2, 1)
    has_title = False

    def __init__(self) -> None:
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)  # moves the panel
        self._time = QLabel()
        self._date = QLabel()
        self._date.setObjectName("quiet")
        self._layout.setSpacing(0)
        self._layout.addStretch()
        for label in (self._time, self._date):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._layout.addWidget(label)
        self._layout.addStretch()
        timer = QTimer(self)
        timer.timeout.connect(self._tick)
        timer.start(1000)
        self._tick()

    def _tick(self) -> None:
        now = QTime.currentTime()
        today = date.today()
        self._time.setText(QLocale().toString(now, QLocale.FormatType.ShortFormat))
        self._date.setText(f"{today:%A}, {today:%B} {today.day}")

    def _draw(self, data: dict[str, Any]) -> None:
        self._tick()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Fill the panel with the time, and keep the longest date on one line."""
        size = self._largest("00:00 PM", int(self.height() * 0.6))
        small = self._largest("Wednesday, September 30", min(max(size // 4, 13), 24))
        self._time.setStyleSheet(f"font-size: {size}px; font-weight: 500;")
        self._date.setStyleSheet(f"font-size: {small}px;")

    def _largest(self, text: str, limit: int) -> int:
        """The font size in pixels with which the text is not wider than the panel."""
        font = QFont(self.font())
        font.setWeight(QFont.Weight.Medium)
        font.setPixelSize(100)
        width = QFontMetrics(font).horizontalAdvance(text)
        return max(1, min(limit, int(self.width() * 95 / width)))


class ListPanelView(PanelView):
    def __init__(self) -> None:
        super().__init__()
        self.entry = QLineEdit()
        self.entry.setPlaceholderText("Add an item")
        self.entry.setMaxLength(200)
        self.entry.returnPressed.connect(self._add)
        self.items = QListWidget()
        self.items.setWordWrap(True)
        self.items.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.items.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.items.itemChanged.connect(self._change)
        self.remove = QPushButton("Remove ticked items")
        self.remove.clicked.connect(self._remove)
        self._layout.setSpacing(8)
        for widget in (self.entry, self.items, self.remove):
            self._layout.addWidget(widget)

    def _draw(self, data: dict[str, Any]) -> None:
        position = self.items.verticalScrollBar().value()
        self.items.blockSignals(True)
        self.items.clear()
        for item in data["items"]:
            row = QListWidgetItem(_capital(item["text"]))
            row.setData(_ID, item["id"])
            done = item["done"]
            row.setCheckState(Qt.CheckState.Checked if done else Qt.CheckState.Unchecked)
            if done:
                font = row.font()
                font.setStrikeOut(True)
                row.setFont(font)
                row.setForeground(self.palette().placeholderText())
            self.items.addItem(row)
        self.items.blockSignals(False)
        self.items.verticalScrollBar().setValue(position)
        self.remove.setVisible(any(item["done"] for item in data["items"]))

    def _add(self) -> None:
        text = self.entry.text().strip()
        if text:
            self.acted.emit("add", {"text": text})
            self.entry.clear()

    def _change(self, row: QListWidgetItem) -> None:
        done = row.checkState() == Qt.CheckState.Checked
        self.acted.emit("set_done", {"id": row.data(_ID), "done": done})

    def _remove(self) -> None:
        """Remove the items that were shown as ticked, not those ticked by voice since."""
        items = self._data["items"] if self._data else []
        self.acted.emit("remove_done", {"ids": [item["id"] for item in items if item["done"]]})


class TimersView(PanelView):
    smallest = (2, 1)

    def __init__(self) -> None:
        super().__init__()
        self.empty = QLabel("No timers")
        self.empty.setObjectName("quiet")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.rows = QTreeWidget()  # a list with two columns: the label and the time left
        self.rows.setColumnCount(2)
        self.rows.setHeaderHidden(True)
        self.rows.setRootIsDecorated(False)
        self.rows.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.rows.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.rows.header().setStretchLastSection(False)
        self.rows.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.rows.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._layout.addWidget(self.empty, 1)
        self._layout.addWidget(self.rows, 1)
        self.rows.hide()

    def _draw(self, data: dict[str, Any]) -> None:
        position = self.rows.verticalScrollBar().value()
        self.rows.clear()
        large = QFont(self.font())
        large.setPixelSize(26)
        for timer in data["timers"]:
            minutes, seconds = divmod(timer["seconds_left"], 60)
            hours, minutes = divmod(minutes, 60)
            left = f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"
            row = QTreeWidgetItem([_capital(timer["label"]) or "Timer", left])
            row.setFont(1, large)
            row.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.rows.addTopLevelItem(row)
        self.rows.verticalScrollBar().setValue(position)
        self.rows.setVisible(bool(data["timers"]))
        self.empty.setVisible(not data["timers"])


class ConversationView(PanelView):
    def __init__(self) -> None:
        super().__init__()
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        self.text.document().setDocumentMargin(0)
        self.text.setPlaceholderText("What you say and the answers appear here.")
        self._layout.addWidget(self.text)
        bar = self.text.verticalScrollBar()
        bar.rangeChanged.connect(lambda _, end: bar.setValue(end))  # stay at the last message

    def _draw(self, data: dict[str, Any]) -> None:
        self.text.clear()
        cursor = self.text.textCursor()
        colors = self.palette()
        for message in data["messages"]:
            is_user = message["speaker"] == "user"
            block = QTextBlockFormat()
            block.setTopMargin(14 if is_user else 4)
            style = QTextCharFormat()
            style.setForeground(colors.placeholderText() if is_user else colors.text())
            if not cursor.atStart():
                cursor.insertBlock()
            cursor.setBlockFormat(block)
            cursor.insertText(message["text"], style)  # as plain text, never as HTML


VIEWS: dict[str, type[PanelView]] = {
    "clock": ClockView,
    "list": ListPanelView,
    "timers": TimersView,
    "conversation": ConversationView,
}
