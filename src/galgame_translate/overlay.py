"""透明、置頂、滑鼠可穿透的譯文視窗，並持續跟隨遊戲視窗。目前支援 Linux（X11 與 XWayland）。"""

import os
import signal
import threading
from collections.abc import Callable

from .x11 import X11, Window

MARGIN = 8
FOLLOW_MS = 100


def place(window: Window, crop, size: tuple[int, int]) -> tuple[int, int]:
    """譯文放在字幕區上方，空間不足時改放下方。回傳螢幕座標。"""
    x, y, w, h = crop
    left = window.x + int(x * window.width)
    top = window.y + int(y * window.height)
    above = top - size[1] - MARGIN
    if above >= window.y:
        return left, above
    below = top + int(h * window.height) + MARGIN
    return left, min(below, window.y + window.height - size[1])


def run(
    window_id: int,
    crop,
    interval: float,
    work: Callable[[object], str | None],
) -> None:
    """work 收到字幕區畫面，回傳要顯示的文字；None 表示維持不變。在背景執行緒呼叫。"""
    # Wayland 不允許程式自行置頂或定位，所以固定走 XWayland；座標一律使用實際像素
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    from PySide6.QtCore import QObject, QRect, Qt, QTimer, Signal
    from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
    from PySide6.QtWidgets import QApplication, QWidget

    flags = Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap

    class Overlay(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("GalGame Translate")
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.X11BypassWindowManagerHint
                | Qt.WindowType.WindowTransparentForInput
                | Qt.WindowType.WindowDoesNotAcceptFocus
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.text = ""
            self.x11 = X11()
            timer = QTimer(self)
            timer.timeout.connect(self.follow)
            timer.start(FOLLOW_MS)

        def set_text(self, text: str) -> None:
            self.text = text
            self.follow()
            self.update()

        def follow(self) -> None:
            window = self.x11.window(window_id)
            if window is None and not self.x11.exists(window_id):
                QApplication.quit()  # 遊戲已關閉
                return
            # 切到其他程式時隱藏，避免蓋住別的視窗
            if not self.text or window is None or self.x11.active_window() != window_id:
                self.hide()
                return
            font = QFont("Noto Sans CJK TC")
            font.setPixelSize(max(16, window.height // 30))
            self.setFont(font)
            self.padding = font.pixelSize() // 2
            width = max(int(crop[2] * window.width), 200)
            inner = QRect(0, 0, width - 2 * self.padding, 10000)
            box = QFontMetrics(font).boundingRect(inner, flags, self.text)
            size = (box.width() + 2 * self.padding + 2, box.height() + 2 * self.padding)
            target = QRect(*place(window, crop, size), *size)
            if self.geometry() != target:
                self.setGeometry(target)
            if not self.isVisible():
                self.show()
                self.raise_()

        def paintEvent(self, _event) -> None:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(20, 18, 28, 215))
            painter.drawRoundedRect(self.rect(), self.padding / 2, self.padding / 2)
            painter.setPen(QColor("white"))
            inset = self.padding
            painter.drawText(self.rect().adjusted(inset, inset, -inset, -inset), flags, self.text)

    class Bridge(QObject):
        text = Signal(str)
        failed = Signal(str)

    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    signal.signal(signal.SIGINT, lambda *_: app.quit())  # 計時器會讓 Python 有機會處理 Ctrl+C
    overlay = Overlay()
    bridge = Bridge()
    bridge.text.connect(overlay.set_text)
    errors: list[str] = []
    bridge.failed.connect(lambda message: (errors.append(message), app.quit()))
    stop = threading.Event()

    def loop() -> None:
        try:
            with X11() as x11:
                while not stop.wait(interval):
                    window = x11.window(window_id)
                    image = x11.capture(window, crop) if window else None
                    text = work(image) if image is not None else None
                    if text is not None and not stop.is_set():
                        bridge.text.emit(text)
        except Exception as error:  # 背景執行緒的錯誤要交回主執行緒顯示
            bridge.failed.emit(f"{type(error).__name__}: {error}")

    worker = threading.Thread(target=loop, daemon=True)
    worker.start()
    app.exec()
    stop.set()
    worker.join(10)
    overlay.x11.close()
    if errors:
        raise RuntimeError(errors[0])
