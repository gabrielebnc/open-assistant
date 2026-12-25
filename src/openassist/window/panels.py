"""How each kind of panel looks in the window."""

from datetime import date
from typing import Any

from PySide6.QtCore import QLocale, Qt, QTime, QTimer, Signal
from PySide6.QtWidgets import (
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

_ID = Qt.ItemDataRole.UserRole


def _label(points: int) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    font = label.font()
    font.setPointSize(points)
    label.setFont(font)
    return label


class PanelView(QWidget):
    """Shows the data of one panel. `acted` carries an action and its arguments."""

    acted = Signal(str, object)

    def __init__(self) -> None:
        super().__init__()
        self._data: dict[str, Any] | None = None

    def show_data(self, data: dict[str, Any]) -> None:
        """Redraw only for new data, so that scrolling and selecting are not disturbed."""
        if data != self._data:
            self._data = data
            self._draw(data)

    def forget(self) -> None:
        """Draw the next data in any case, because an action of the user was not accepted."""
        self._data = None

    def _draw(self, data: dict[str, Any]) -> None:
        raise NotImplementedError


class ClockView(PanelView):
    """Uses the clock of this computer, so it is right without a connection too."""

    def __init__(self) -> None:
        super().__init__()
        self._time = _label(48)
        self._date = _label(16)
        layout = QVBoxLayout(self)
        layout.addStretch()
        layout.addWidget(self._time)
        layout.addWidget(self._date)
        layout.addStretch()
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


class ListPanelView(PanelView):
    def __init__(self) -> None:
        super().__init__()
        self.entry = QLineEdit()
        self.entry.setPlaceholderText("Add an item")
        self.entry.setMaxLength(200)
        self.entry.returnPressed.connect(self._add)
        self.items = QListWidget()
        self.items.setWordWrap(True)
        self.items.itemChanged.connect(self._change)
        self.remove = QPushButton("Remove ticked items")
        self.remove.clicked.connect(self._remove)
        layout = QVBoxLayout(self)
        for widget in (self.entry, self.items, self.remove):
            layout.addWidget(widget)

    def _draw(self, data: dict[str, Any]) -> None:
        position = self.items.verticalScrollBar().value()
        self.items.blockSignals(True)
        self.items.clear()
        for item in data["items"]:
            row = QListWidgetItem(item["text"][:1].upper() + item["text"][1:])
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
        self.remove.setEnabled(any(item["done"] for item in data["items"]))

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
    def __init__(self) -> None:
        super().__init__()
        self.text = _label(20)
        self.text.setWordWrap(True)
        QVBoxLayout(self).addWidget(self.text)

    def _draw(self, data: dict[str, Any]) -> None:
        lines = []
        for timer in data["timers"]:
            minutes, seconds = divmod(timer["seconds_left"], 60)
            hours, minutes = divmod(minutes, 60)
            left = f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"
            label = timer["label"]
            lines.append(f"{label[:1].upper()}{label[1:]}  {left}" if label else left)
        self.text.setText("\n".join(lines) or "No timers")


class ConversationView(PanelView):
    def __init__(self) -> None:
        super().__init__()
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        QVBoxLayout(self).addWidget(self.text)

    def _draw(self, data: dict[str, Any]) -> None:
        self.text.setPlainText(
            "\n".join(
                f"{'You' if message['speaker'] == 'user' else 'Assistant'}: {message['text']}"
                for message in data["messages"]
            )
        )
        bar = self.text.verticalScrollBar()
        bar.setValue(bar.maximum())


VIEWS: dict[str, type[PanelView]] = {
    "clock": ClockView,
    "list": ListPanelView,
    "timers": TimersView,
    "conversation": ConversationView,
}
