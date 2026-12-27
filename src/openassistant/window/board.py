"""The surface of the window: panels on the grid, which the user moves and resizes."""

from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QEnterEvent, QMouseEvent, QPainter, QPaintEvent, QPen, QResizeEvent
from PySide6.QtWidgets import QLabel, QToolButton, QVBoxLayout, QWidget

from openassistant.window.grid import COLUMNS, ROWS, Area, Areas, move, place, resize
from openassistant.window.panels import PanelView
from openassistant.window.style import GAP, RADIUS

_EDGE = GAP // 2 + 8  # how near to its edge the pointer resizes a panel
_CORNER = _EDGE + 12
_PADDING = GAP // 2 + 16

_Edges = frozenset[str]
_CURSORS = {
    frozenset({"left"}): Qt.CursorShape.SizeHorCursor,
    frozenset({"right"}): Qt.CursorShape.SizeHorCursor,
    frozenset({"top"}): Qt.CursorShape.SizeVerCursor,
    frozenset({"bottom"}): Qt.CursorShape.SizeVerCursor,
    frozenset({"left", "top"}): Qt.CursorShape.SizeFDiagCursor,
    frozenset({"right", "bottom"}): Qt.CursorShape.SizeFDiagCursor,
    frozenset({"right", "top"}): Qt.CursorShape.SizeBDiagCursor,
    frozenset({"left", "bottom"}): Qt.CursorShape.SizeBDiagCursor,
}


class Card(QWidget):
    """One panel. Its rectangle includes half of the gap, so that the gap resizes it too."""

    # The edges, or none to move the panel, and where on the screen the pointer was and is.
    dragged = Signal(object, QPoint, QPoint)
    dropped = Signal(object, QPoint, QPoint)

    def __init__(self, title: str, view: PanelView, parent: QWidget) -> None:
        super().__init__(parent)
        self.view = view
        self.smallest = view.smallest
        self._grabbed: tuple[_Edges, QPoint] | None = None
        self._is_lit = False
        view.lit.connect(self._light)
        self.setMouseTracking(True)
        self.setAccessibleName(title)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(_PADDING, _PADDING, _PADDING, _PADDING)
        layout.setSpacing(10)
        label = QLabel(title)
        label.setObjectName("title")
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        label.setVisible(view.has_title)
        layout.addWidget(label)
        layout.addWidget(view, 1)
        self.close_button = QToolButton(self)
        self.close_button.setObjectName("close")
        self.close_button.setText("\N{MULTIPLICATION SIGN}")
        self.close_button.setToolTip("Close this panel. The menu Panels brings it back.")
        self.close_button.setAccessibleName(f"Close {title}")
        self.close_button.setFixedSize(22, 22)
        self.close_button.setCursor(Qt.CursorShape.ArrowCursor)
        self.close_button.hide()
        view.setCursor(Qt.CursorShape.ArrowCursor)  # not the one of the edge crossed last

    def _light(self, is_lit: bool) -> None:
        self._is_lit = is_lit
        # Else the button could not be seen on the accent colour.
        self.close_button.setStyleSheet(
            "QToolButton:!hover { color: palette(base); }" if is_lit else ""
        )
        self.update()

    def _edges_at(self, point: QPoint) -> _Edges:
        x, y = point.x(), point.y()
        far_x, far_y = self.width() - x, self.height() - y
        near = _CORNER if min(x, y, far_x, far_y) <= _EDGE else 0
        horizontal = {"left"} if x <= near else {"right"} if far_x <= near else set()
        vertical = {"top"} if y <= near else {"bottom"} if far_y <= near else set()
        return frozenset(horizontal | vertical)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            edges = self._edges_at(event.position().toPoint())
            self._grabbed = (edges, event.globalPosition().toPoint())
            if not edges:
                self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._grabbed:
            edges, start = self._grabbed
            self.dragged.emit(edges, start, event.globalPosition().toPoint())
        else:
            edges = self._edges_at(event.position().toPoint())
            self.setCursor(_CURSORS.get(edges, Qt.CursorShape.OpenHandCursor))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._grabbed and event.button() == Qt.MouseButton.LeftButton:
            edges, start = self._grabbed
            self._grabbed = None
            self.unsetCursor()
            self.dropped.emit(edges, start, event.globalPosition().toPoint())

    def resizeEvent(self, event: QResizeEvent) -> None:
        self.close_button.move(self.width() - _EDGE - self.close_button.width() - 1, _EDGE + 1)

    def enterEvent(self, event: QEnterEvent) -> None:
        self.close_button.show()
        self.update()

    def leaveEvent(self, event: QEvent) -> None:
        self.close_button.hide()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors = self.palette()
        half = GAP / 2 + 0.5
        card = QRectF(self.rect()).adjusted(half, half, -half, -half)
        painter.setPen(QPen((colors.accent() if self._is_lit else colors.mid()).color(), 1))
        painter.setBrush(colors.accent() if self._is_lit else colors.base())
        painter.drawRoundedRect(card, RADIUS, RADIUS)
        if self.close_button.isVisible():  # show where it can be resized
            painter.setPen(
                QPen(
                    (colors.base() if self._is_lit else colors.placeholderText()).color(),
                    2,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            inner = card.adjusted(5, 5, -5, -5)
            size = 2 * (RADIUS - 5)
            corner = QRectF(inner.right() - size, inner.bottom() - size, size, size)
            painter.drawArc(corner, -75 * 16, 60 * 16)


class Board(QWidget):
    """Keeps the panels on the grid. `areas` has the open ones, `closed` the place of the others."""

    changed = Signal(str, bool)  # a panel was opened or closed

    def __init__(self) -> None:
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.cards: dict[str, Card] = {}
        self.areas: Areas = {}
        self.closed: dict[str, Area] = {}
        self._target: Area | None = None  # where a panel lands, while the user drags one
        self.message = QLabel("", self)
        self.message.setObjectName("message")
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.message.hide()
        self._message_timer = QTimer(self)
        self._message_timer.setSingleShot(True)
        self._message_timer.timeout.connect(self.message.hide)

    def add(self, name: str, title: str, view: PanelView, area: Area, is_open: bool) -> None:
        card = Card(title, view, self)
        self.cards[name] = card
        self.closed[name] = area
        card.dragged.connect(lambda *drag: self._drag(name, *drag))
        card.dropped.connect(lambda *drag: self._drop(name, *drag))
        card.close_button.clicked.connect(lambda: self.set_open(name, False))
        if is_open:
            self.set_open(name, True)

    def set_open(self, name: str, is_open: bool) -> None:
        if is_open and name in self.closed:
            self.areas = place(self.areas, self._smallest(), name, self.closed[name])
            if name in self.areas:
                del self.closed[name]
        elif not is_open and name in self.areas:
            self.closed[name] = self.areas[name]
            self.areas = {other: area for other, area in self.areas.items() if other != name}
        self.cards[name].setVisible(name in self.areas)
        self._arrange(self.areas)
        self.changed.emit(name, name in self.areas)

    def tell(self, text: str, milliseconds: int = 0) -> None:
        """Show a message over the panels, for some time or until the next one."""
        self._message_timer.stop()
        self.message.setText(text)
        self.message.setVisible(bool(text))
        self._place_message()
        if milliseconds:
            self._message_timer.start(milliseconds)

    def _smallest(self) -> dict[str, tuple[int, int]]:
        return {name: card.smallest for name, card in self.cards.items()}

    def _cell(self) -> int:
        space = self.contentsRect()
        return max(1, min((space.width() - GAP) // COLUMNS, (space.height() - GAP) // ROWS))

    def _rectangle(self, area: Area) -> QRect:
        """The pixels of an area. The grid is in the middle of the window."""
        cell = self._cell()
        space = self.contentsRect()
        x = space.x() + (space.width() - COLUMNS * cell) // 2
        y = space.y() + (space.height() - ROWS * cell) // 2
        return QRect(
            x + area.left * cell, y + area.top * cell, area.width * cell, area.height * cell
        )

    def _arrange(self, areas: Areas, moving: str | None = None) -> None:
        for name, area in areas.items():
            if name != moving:
                self.cards[name].setGeometry(self._rectangle(area))
        self.update()

    def _dragged(self, name: str, edges: _Edges, start: QPoint, now: QPoint) -> Areas:
        """The areas if the user lets go of the panel now."""
        area = self.areas[name]
        cell = self._cell()
        columns, rows = round((now - start).x() / cell), round((now - start).y() / cell)
        if edges:
            by = {"left": columns, "right": columns, "top": rows, "bottom": rows}
            wanted = area._replace(**{edge: getattr(area, edge) + by[edge] for edge in edges})
            return resize(self.areas, self._smallest(), name, wanted)
        corner = self._rectangle(Area(0, 0, 1, 1)).topLeft()
        pointer = self.mapFromGlobal(now) - corner
        under = (pointer.x() // cell, pointer.y() // cell)
        return move(self.areas, self._smallest(), name, area.left + columns, area.top + rows, under)

    def _drag(self, name: str, edges: _Edges, start: QPoint, now: QPoint) -> None:
        areas = self._dragged(name, edges, start, now)
        self._target = areas[name]
        self.cards[name].raise_()
        self.message.raise_()
        if edges:
            self._arrange(areas)
        else:
            self._arrange(areas, moving=name)
            self.cards[name].move(self._rectangle(self.areas[name]).topLeft() + now - start)

    def _drop(self, name: str, edges: _Edges, start: QPoint, now: QPoint) -> None:
        self._target = None
        self.areas = self._dragged(name, edges, start, now)
        self._arrange(self.areas)

    def _place_message(self) -> None:
        self.message.adjustSize()
        space = self.contentsRect()
        x = space.center().x() - self.message.width() // 2
        bottom = space.bottom() - 24 - self.message.height()
        self.message.move(x, bottom if self.cards else space.center().y())
        self.message.raise_()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Beside the panels, and at the top of the window, the user moves the window."""
        handle = self.window().windowHandle()
        if handle and event.button() == Qt.MouseButton.LeftButton:
            handle.startSystemMove()

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._arrange(self.areas)
        self._place_message()

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ContentsRectChange:  # macOS reports its title bar late
            self._arrange(self.areas)
            self._place_message()
        return super().event(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), self.palette().window())
        if self._target is None:
            return
        painter.setPen(QPen(self.palette().mid().color(), 1))
        for column in range(COLUMNS):
            for row in range(ROWS):
                self._paint_area(painter, Area(column, row, column + 1, row + 1))
        accent = self.palette().accent().color()
        painter.setPen(QPen(accent, 2))
        accent.setAlpha(50)
        painter.setBrush(accent)
        self._paint_area(painter, self._target)

    def _paint_area(self, painter: QPainter, area: Area) -> None:
        half = GAP / 2 + 1
        rectangle = QRectF(self._rectangle(area)).adjusted(half, half, -half, -half)
        painter.drawRoundedRect(rectangle, RADIUS, RADIUS)
