"""譯文視窗：透明、置頂、滑鼠可穿透，顯示在遊戲字幕旁邊。"""

import os

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QPainter
from PySide6.QtWidgets import QWidget

FLAGS = Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap
MARGIN = 8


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


class Overlay(QWidget):
    def __init__(self, screen_api):
        super().__init__(None)
        self.screen_api = screen_api
        self.text = ""
        self.captured: int | None = None  # 無法避開擷取時的視窗代號，由擷取端塗掉
        self.setWindowTitle("GalGame 譯文")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

    def show_text(self, text: str, game, subtitle) -> None:
        """game 是左上寬高，subtitle 是相對於遊戲畫面的左上右下，都是實際像素。"""
        left, top, right, bottom = subtitle
        screens = [(s.geometry(), s.devicePixelRatio()) for s in QGuiApplication.screens()]
        window = to_logical(QRect(*game), screens)
        ratio = game[2] / max(1, window.width())
        box = QRect(window.topLeft() + QPoint(round(left / ratio), round(top / ratio)),
                    QSize(round((right - left) / ratio), round((bottom - top) / ratio)))
        font = QFont("Microsoft JhengHei UI")
        font.setPixelSize(max(16, window.height() // 28))
        self.setFont(font)
        self.padding = font.pixelSize() // 2
        width = min(max(box.width(), window.width() * 6 // 10), window.width())
        inner = QRect(0, 0, width - 2 * self.padding, 10000)
        needed = QFontMetrics(font).boundingRect(inner, FLAGS, text)
        size = QSize(needed.width() + 2 * self.padding + 2, needed.height() + 2 * self.padding)
        target = QRect(place(window, box, size), size)
        if text != self.text:
            self.text = text
            self.update()
        if self.geometry() != target:
            self.setGeometry(target)
        if not self.isVisible():
            self.show()
            # 測試與直播時可以用環境變數讓擷取程式看得到譯文
            handle = int(self.winId())
            hidden = (not os.environ.get("GALGAME_TRANSLATE_CAPTURABLE")
                      and self.screen_api.hide_from_capture(handle))
            self.captured = None if hidden else handle

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 22, 31, 225))
        painter.drawRoundedRect(self.rect(), self.padding / 2, self.padding / 2)
        painter.setPen(QColor("white"))
        inset = self.padding
        painter.drawText(self.rect().adjusted(inset, inset, -inset, -inset), FLAGS, self.text)
