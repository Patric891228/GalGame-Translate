"""譯文視窗：透明、置頂、滑鼠可穿透，顯示在遊戲文字旁邊。"""

import re

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

from . import theme

FLAGS = Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap
MARGIN = 10
SPEAKER = re.compile(r"^([^「」：:，。！？]{1,12})[：:]?\s*(「.*)$", re.DOTALL)

Box = tuple[int, int, int, int]


def split_speaker(text: str) -> tuple[str, str]:
    """「美咲：「你好」」拆成人名與台詞。"""
    match = SPEAKER.match(text)
    return (match[1].strip(), match[2]) if match else ("", text)


def to_logical(area: QRect, screens: list[tuple[QRect, float]]) -> QRect:
    """實際像素轉成 Qt 座標。每個螢幕的左上角相同，只有大小依縮放比例改變。"""
    for geometry, ratio in screens:
        native = QRect(geometry.topLeft(), geometry.size() * ratio)
        if native.contains(area.center()):
            offset = (area.topLeft() - geometry.topLeft()) / ratio
            return QRect(geometry.topLeft() + offset, area.size() / ratio)
    return area


def place(game: QRect, subtitle: QRect, size: QSize) -> QPoint:
    """放在字幕上方，空間不足時放下方，並保持在遊戲視窗內。"""
    top = subtitle.top() - size.height() - MARGIN
    if top < game.top():
        top = min(subtitle.bottom() + MARGIN, game.bottom() - size.height())
    left = max(game.left(), min(subtitle.left(), game.right() - size.width()))
    return QPoint(left, top)


def choice_column(game: QRect, boxes: list[QRect], width: int) -> int:
    """選項譯文排成一欄的左邊界：優先放右側，其次左側。"""
    gap = max(box.height() for box in boxes)
    right = max(box.right() for box in boxes) + gap
    if right + width <= game.right():
        return right
    left = min(box.left() for box in boxes) - gap - width
    return left if left >= game.left() else game.right() - width


class Label(QWidget):
    """一段浮在遊戲上的譯文。"""

    def __init__(self, screen_api):
        super().__init__(None)
        self.screen_api = screen_api
        self.name = self.text = ""
        self.size_px = 20
        self.captured: int | None = None  # 會被擷取到時的視窗代號，由擷取端塗掉
        self.setWindowTitle("GalGame 譯文")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

    def measure(self, text: str, size_px: int, width: int) -> QSize:
        """設定內容並回傳需要的大小。"""
        name, body = split_speaker(text)
        if (name, body, size_px) != (self.name, self.text, self.size_px):
            self.name, self.text, self.size_px = name, body, size_px
            self.update()
        across, down = self._padding()
        box = QFontMetrics(theme.font(size_px)).boundingRect(
            QRect(0, 0, width - 2 * across, 10000), FLAGS, body)
        name_box = QFontMetrics(theme.font(self._name_size())).horizontalAdvance(name)
        height = box.height() + (self._name_height() if name else 0)
        return QSize(max(box.width(), name_box) + 2 * across + 2, height + 2 * down)

    def _padding(self) -> tuple[int, int]:
        return round(self.size_px * 0.85), round(self.size_px * 0.5)

    def _name_size(self) -> int:
        return max(12, round(self.size_px * 0.68))

    def _name_height(self) -> int:
        return round(self._name_size() * 1.45)

    def set_shared(self, shared: bool) -> None:
        handle = int(self.winId())
        hidden = self.screen_api.set_capturable(handle, shared) and not shared
        self.captured = None if hidden else handle

    def show_at(self, area: QRect, shared: bool) -> None:
        if self.geometry() != area:
            self.setGeometry(area)
        if not self.isVisible():
            self.show()
            self.set_shared(shared)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(255, 255, 255, 46), 1))
        painter.setBrush(QColor(24, 19, 46, 226))
        radius = min(self.size_px * 0.6, self.height() / 2)
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), radius, radius)
        across, down = self._padding()
        area = self.rect().adjusted(across, down, -across, -down)
        if self.name:
            painter.setPen(QColor(theme.SAKURA))
            painter.setFont(theme.font(self._name_size()))
            painter.drawText(area, Qt.AlignmentFlag.AlignLeft, self.name)
            area.setTop(area.top() + self._name_height())
        painter.setPen(QColor(theme.TEXT))
        painter.setFont(theme.font(self.size_px))
        painter.drawText(area, FLAGS, self.text)


class Overlay:
    """管理字幕與選項的所有譯文視窗。"""

    def __init__(self, screen_api, shared: bool = True):
        self.screen_api = screen_api
        self.shared = shared  # 分享螢幕與錄影時看得到譯文
        self.subtitle = Label(screen_api)
        self.choices: list[Label] = []

    def captured(self) -> list[int]:
        return [label.captured for label in (self.subtitle, *self.choices) if label.captured]

    def set_shared(self, shared: bool) -> None:
        self.shared = shared
        for label in (self.subtitle, *self.choices):
            if label.isVisible():
                label.set_shared(shared)

    def show(self, game: Box, line: tuple[str, Box] | None, choices: list[tuple[str, Box]]) -> None:
        """game 是左上寬高，其餘是相對於遊戲畫面的左上右下，都是實際像素。"""
        screens = [(s.geometry(), s.devicePixelRatio()) for s in QGuiApplication.screens()]
        window = to_logical(QRect(*game), screens)
        ratio = game[2] / max(1, window.width())

        def local(box: Box) -> QRect:
            left, top, right, bottom = (round(value / ratio) for value in box)
            return QRect(window.topLeft() + QPoint(left, top), QSize(right - left, bottom - top))

        size_px = max(17, window.height() // 27)
        if line:
            box = local(line[1])
            width = min(max(box.width(), window.width() * 6 // 10), window.width())
            size = self.subtitle.measure(line[0], size_px, width)
            self.subtitle.show_at(QRect(place(window, box, size), size), self.shared)
        else:
            self.subtitle.hide()

        while len(self.choices) < len(choices):
            self.choices.append(Label(self.screen_api))
        for label in self.choices[len(choices):]:
            label.hide()
        if choices:
            boxes = [local(box) for _, box in choices]
            small = max(15, round(size_px * 0.85))
            sizes = [label.measure(text, small, window.width() * 4 // 10)
                     for label, (text, _) in zip(self.choices, choices)]
            left = choice_column(window, boxes, max(size.width() for size in sizes))
            for label, box, size in zip(self.choices, boxes, sizes):
                top = box.center().y() - size.height() // 2
                label.show_at(QRect(QPoint(left, top), size), self.shared)

    def hide(self) -> None:
        for label in (self.subtitle, *self.choices):
            label.hide()

    def close(self) -> None:
        for label in (self.subtitle, *self.choices):
            label.close()
