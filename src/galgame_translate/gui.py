"""簡單圖形介面：選模型、下載、翻譯文字與截圖。"""

import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPoint, QRect, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from . import bench_ocr, bench_translate, download, hardware
from .models import MODELS, TIERS, recommend

STYLE = """
* { font-family: "Microsoft JhengHei UI", "Noto Sans CJK TC", sans-serif; font-size: 15px; }
QMainWindow, QWidget#page, QMessageBox { background: #14161F; }
QLabel { color: #ECEEF5; }
QLabel#title { font-size: 24px; font-weight: 700; }
QLabel#muted { color: #A3A9BF; font-size: 13px; }
QFrame#card { background: #1D2030; border: 1px solid #2B2F44; border-radius: 14px; }
QPlainTextEdit, QComboBox {
    background: #14161F; color: #ECEEF5; border: 1px solid #3A3F58; border-radius: 10px; padding: 8px;
    selection-background-color: #F4A3BE; selection-color: #2A1420; }
QPlainTextEdit#source { font-family: "Yu Gothic UI", "Noto Sans CJK JP", sans-serif; font-size: 18px; }
QPlainTextEdit#result { font-size: 20px; }
QPlainTextEdit:focus, QComboBox:focus { border-color: #F4A3BE; }
QComboBox QAbstractItemView { background: #1D2030; color: #ECEEF5; }
QPushButton {
    background: #262A3D; color: #ECEEF5; border: 1px solid #3A3F58; border-radius: 10px;
    padding: 0 18px; min-height: 42px; }
QPushButton:hover, QPushButton:focus { border-color: #F4A3BE; }
QPushButton#primary { background: #F4A3BE; color: #2A1420; border: 0; font-weight: 700; }
QPushButton#primary:hover, QPushButton#primary:focus { background: #FFC6D8; }
QPushButton:disabled, QPushButton#primary:disabled { background: #22263A; color: #8A90A8; border: 1px solid #2B2F44; }
QProgressBar { background: #2B2F44; border: 0; border-radius: 4px; max-height: 8px; }
QProgressBar::chunk { background: #F4A3BE; border-radius: 4px; }
"""


def app_folder() -> Path:
    return Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()


def to_bgr(image: QImage) -> np.ndarray:
    image = image.convertToFormat(QImage.Format.Format_BGR888)
    data = np.frombuffer(image.constBits(), np.uint8)
    rows = data.reshape(image.height(), image.bytesPerLine())
    return rows[:, : image.width() * 3].reshape(image.height(), image.width(), 3).copy()


class Engine:
    """OCR 與翻譯引擎。除了 close，其餘方法都只在同一條背景執行緒呼叫。"""

    def __init__(self):
        self.server: bench_translate.Server | None = None
        self.model: Path | None = None
        self.closing = False
        self._ocr: Callable | None = None

    def start(self, command: Path, model: Path) -> float:
        self.stop()
        if self.closing:
            raise download.Cancelled
        # auto：由 llama.cpp 依可用的顯示卡記憶體決定放多少層到 GPU
        self.server = bench_translate.Server([str(command)], model, "auto")
        self.model = model
        try:
            if self.closing:
                raise download.Cancelled
            self.server.__enter__()
            return bench_translate.warm_up(self.server, model)
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        server, self.server = self.server, None
        if server:
            server.__exit__()

    def recognize(self, image: np.ndarray) -> str:
        if self._ocr is None:
            self._ocr = bench_ocr.ENGINES["meiki"]()
        return self._ocr(image).strip()

    def translate(self, text: str) -> tuple[str, float]:
        if self.server is None:
            raise RuntimeError("請先啟動翻譯模型")
        begin = time.perf_counter()
        result = self.server.chat(bench_translate.build_request(self.model, text, [], {}))
        return result, time.perf_counter() - begin

    def close(self) -> None:
        self.closing = True
        if self.server:
            self.server.process.kill()  # 讓等待中的背景工作立刻結束


class Screenshot(QWidget):
    """顯示截圖，拖曳框選字幕區。"""

    selected = Signal(QImage)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("截圖")
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.image = QImage()
        self.area = QRect()  # 以圖片像素表示
        self._origin: QPoint | None = None

    def set_image(self, image: QImage) -> None:
        if image.size() != self.image.size():
            self.area = QRect()  # 同一個遊戲的截圖大小相同，沿用上次的框選
        self.image = image
        self.update()
        if not self.area.isEmpty():
            self.selected.emit(image.copy(self.area))

    def _target(self) -> QRect:
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect(QPoint((self.width() - size.width()) // 2,
                            (self.height() - size.height()) // 2), size)

    def _to_image(self, point: QPoint) -> QPoint:
        target = self._target()
        x = (point.x() - target.x()) * self.image.width() // max(1, target.width())
        y = (point.y() - target.y()) * self.image.height() // max(1, target.height())
        return QPoint(min(max(x, 0), self.image.width() - 1),
                      min(max(y, 0), self.image.height() - 1))

    def mousePressEvent(self, event) -> None:
        if not self.image.isNull() and event.button() == Qt.MouseButton.LeftButton:
            self._origin = self._to_image(event.position().toPoint())

    def mouseMoveEvent(self, event) -> None:
        if self._origin is not None:
            self.area = QRect(self._origin, self._to_image(event.position().toPoint())).normalized()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._origin is None:
            return
        self._origin = None
        if self.area.width() < 12 or self.area.height() < 12:
            self.area = QRect()
        else:
            self.selected.emit(self.image.copy(self.area))
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0F1118"))
        if self.image.isNull():
            painter.setPen(QColor("#A3A9BF"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "開啟或貼上遊戲截圖，再拖曳框選字幕")
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        target = self._target()
        painter.drawImage(target, self.image)
        if not self.area.isEmpty():
            scale = target.width() / self.image.width()
            box = QRect(target.topLeft() + QPoint(round(self.area.x() * scale),
                                                  round(self.area.y() * scale)),
                        QSize(round(self.area.width() * scale), round(self.area.height() * scale)))
            painter.setPen(QPen(QColor("#F4A3BE"), 3))
            painter.drawRect(box)


class Window(QMainWindow):
    _done = Signal(object, object)
    _progress = Signal(str, float)

    def __init__(self, settings: QSettings):
        super().__init__()
        self.settings = settings
        self.engine = Engine()
        self.work = ThreadPoolExecutor(1)  # 引擎一次只做一件事
        self.network = ThreadPoolExecutor(1)
        self.cancel = threading.Event()
        self.downloading = False
        self.loading = False
        self.busy = False
        self.running: str | None = None  # 已啟動的模型代號
        saved = settings.value("folder", "")
        self.folder = Path(saved) if saved and Path(saved).is_dir() else app_folder()
        self._done.connect(lambda callback, value: callback(value))
        self._progress.connect(self.show_progress)
        self.build()
        self.refresh()
        self.submit(self.network, hardware.detect, self.show_hardware)

    # 版面

    def build(self) -> None:
        self.setWindowTitle("GalGame 翻譯器")
        screen = self.screen().availableGeometry()  # 小螢幕或放大顯示時，避免按鈕落在畫面外
        self.resize(min(1120, screen.width() - 40), min(760, screen.height() - 60))
        page = QWidget(objectName="page")
        self.setCentralWidget(page)
        root = QVBoxLayout(page)
        root.setContentsMargins(24, 20, 24, 16)
        root.setSpacing(14)
        root.addWidget(QLabel("GalGame 翻譯器", objectName="title"))

        card = QFrame(objectName="card")
        box = QVBoxLayout(card)
        box.setContentsMargins(18, 14, 18, 14)
        self.hardware = QLabel("正在偵測硬體…", objectName="muted")
        box.addWidget(self.hardware)
        row = QHBoxLayout()
        self.models = QComboBox(accessibleName="翻譯模型")
        for key in MODELS:
            self.models.addItem("", key)
        self.models.setCurrentIndex(max(0, self.models.findData(self.settings.value("model", ""))))
        self.models.currentIndexChanged.connect(self.refresh)
        self.models.activated.connect(
            lambda: self.settings.setValue("model", self.models.currentData()))
        self.action = QPushButton(objectName="primary")
        self.action.clicked.connect(self.on_action)
        self.folder_button = QPushButton("模型位置…")
        self.folder_button.clicked.connect(self.choose_folder)
        row.addWidget(self.models, 1)
        row.addWidget(self.action)
        row.addWidget(self.folder_button)
        box.addLayout(row)
        self.bar = QProgressBar(textVisible=False, maximum=1000)
        self.bar.hide()
        box.addWidget(self.bar)
        root.addWidget(card)

        self.shot = Screenshot()
        self.shot.selected.connect(self.read_image)
        root.addWidget(self.shot, 3)
        row = QHBoxLayout()
        self.open_button = QPushButton("開啟截圖…")
        self.open_button.clicked.connect(self.open_image)
        self.paste_button = QPushButton("貼上截圖")
        self.paste_button.clicked.connect(self.paste_image)
        row.addWidget(self.open_button)
        row.addWidget(self.paste_button)
        row.addWidget(QLabel("在遊戲中按 Win + Shift + S 截圖，再回來貼上", objectName="muted"))
        row.addStretch()
        root.addLayout(row)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        self.source = QPlainTextEdit(objectName="source", accessibleName="日文原文")
        self.source.setPlaceholderText("也可以直接輸入或貼上日文")
        self.source.textChanged.connect(self.refresh)
        self.result = QPlainTextEdit(objectName="result", accessibleName="中文譯文", readOnly=True)
        grid.addWidget(QLabel("日文原文"), 0, 0)
        grid.addWidget(QLabel("中文譯文"), 0, 1)
        grid.addWidget(self.source, 1, 0)
        grid.addWidget(self.result, 1, 1)
        root.addLayout(grid, 2)

        row = QHBoxLayout()
        self.status = QLabel(objectName="muted", wordWrap=True)
        self.status.setAccessibleName("狀態")
        self.translate_button = QPushButton("翻譯", objectName="primary")
        self.translate_button.setToolTip("Ctrl + Enter")
        self.translate_button.clicked.connect(self.translate)
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(QKeySequence(keys), self, self.translate)
        row.addWidget(self.status, 1)
        row.addWidget(self.translate_button)
        root.addLayout(row)

    def refresh(self) -> None:
        model = MODELS[self.models.currentData()]
        for index in range(self.models.count()):
            item = MODELS[self.models.itemData(index)]
            state = "已下載" if download.has_model(self.folder, item) else f"{item.size_gb:.1f} GB"
            name = item.filename.removesuffix(".gguf")
            self.models.setItemText(index, f"{name}　{state}{self.hint(item.key)}")
        ready = download.has_model(self.folder, model) and download.find_server(self.folder)
        if self.downloading:
            text = "取消下載"
        elif self.loading:
            text = "啟動中…"
        elif self.running == model.key:
            text = "停止"
        else:
            text = "啟動" if ready else "下載"
        self.action.setText(text)
        self.action.setEnabled(not self.loading and not self.busy)
        self.models.setEnabled(not self.downloading and not self.loading)
        self.folder_button.setEnabled(not self.downloading and not self.loading and not self.running)
        self.translate_button.setEnabled(
            bool(self.running and self.source.toPlainText().strip())
            and not self.busy and not self.loading)

    recommended: dict[str, str] = {}

    def hint(self, key: str) -> str:
        tiers = [TIERS[tier] for tier, choice in self.recommended.items() if choice == key]
        return f"　建議：{'、'.join(tiers)}" if tiers else ""

    # 背景工作

    def submit(self, pool: ThreadPoolExecutor, work: Callable, done: Callable,
               failed: Callable | None = None) -> None:
        def run() -> None:
            try:
                callback, value = done, work()
            except Exception as error:
                callback, value = failed or self.show_error, error
            if not self.engine.closing:
                self._done.emit(callback, value)

        pool.submit(run)

    def show_error(self, error: Exception) -> None:
        first, _, rest = str(error).partition("\n")
        if isinstance(error, OSError):
            first = f"連線或檔案發生問題：{error}"
        self.status.setText(first or type(error).__name__)
        box = QMessageBox(QMessageBox.Icon.Warning, "發生問題", self.status.text(), parent=self)
        box.setDetailedText(rest)
        box.open()

    def show_hardware(self, hw: hardware.Hardware) -> None:
        gpu = hw.best_gpu
        card = (f"{gpu.name}，顯示卡記憶體可用 {gpu.vram_free_gb:.1f} / {gpu.vram_total_gb:.1f} GB"
                if gpu else "沒有偵測到 NVIDIA 顯示卡")
        self.hardware.setText(f"{card}　·　記憶體 {hw.ram_total_gb:.0f} GB　·　CPU {hw.cpu_cores} 核心")
        free = gpu.vram_free_gb if gpu else 0.0
        self.recommended = {tier: recommend(free, tier).model.key for tier in TIERS}
        if not self.settings.value("model", "") and not self.downloading and not self.loading:
            self.models.setCurrentIndex(self.models.findData(self.recommended["balanced"]))
        self.refresh()

    # 模型

    def choose_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "選擇裡面有 models 與 llama 的資料夾", str(self.folder))
        if not chosen:
            return
        folder = Path(chosen)
        self.folder = folder.parent if folder.name.lower() == "models" else folder
        self.settings.setValue("folder", str(self.folder))
        self.status.setText(f"模型位置：{self.folder}")
        self.refresh()

    def on_action(self) -> None:
        model = MODELS[self.models.currentData()]
        if self.downloading:
            self.cancel.set()
        elif self.running == model.key:
            self.running = None
            self.status.setText("模型已停止")
            self.submit(self.work, self.engine.stop, lambda _: self.refresh())
            self.refresh()
        elif download.has_model(self.folder, model) and download.find_server(self.folder):
            self.start_model(model)
        else:
            self.download_model(model)

    def download_model(self, model) -> None:
        self.downloading = True
        self.cancel.clear()
        folder = self.folder

        def report(label: str, size: int) -> Callable[[int], None]:
            return lambda done: self._progress.emit(
                f"正在下載{label}：{done / 1e9:.2f} / {size / 1e9:.2f} GB", done / size)

        def work() -> None:
            if not download.find_server(folder):
                download.install_server(
                    folder, report("執行程式", download.LLAMA_SIZE), self.cancel)
            if not download.has_model(folder, model):
                download.fetch(model.url, download.model_path(folder, model), model.size,
                               model.sha256, report("翻譯模型", model.size), self.cancel)

        def finish(error: Exception | None) -> None:
            self.downloading = False
            self.bar.hide()
            self.refresh()
            if isinstance(error, download.Cancelled):
                self.status.setText("已取消，下次會從中斷處繼續")
            elif error:
                self.show_error(error)
            else:
                self.start_model(model)

        self.status.setText("正在準備下載…")
        self.bar.setValue(0)
        self.bar.show()
        self.refresh()
        self.submit(self.network, work, finish, finish)

    def show_progress(self, text: str, ratio: float) -> None:
        if self.downloading:
            self.status.setText(text)
            self.bar.setValue(int(ratio * 1000))

    def start_model(self, model) -> None:
        self.loading, self.running = True, None
        server, path = download.find_server(self.folder), download.model_path(self.folder, model)

        def finish(seconds: float) -> None:
            self.loading, self.running = False, model.key
            self.status.setText(f"模型已就緒（暖機 {seconds:.1f} 秒）")
            self.refresh()

        def failed(error: Exception) -> None:
            self.loading = False
            self.refresh()
            self.show_error(error)

        self.status.setText("正在載入模型並暖機，可能需要一分鐘…")
        self.refresh()
        self.submit(self.work, lambda: self.engine.start(server, path), finish, failed)

    # 翻譯

    def open_image(self) -> None:
        name, _ = QFileDialog.getOpenFileName(
            self, "開啟截圖", "", "圖片 (*.png *.jpg *.jpeg *.bmp *.webp)")
        if name:
            self.load_image(QImage(name))

    def paste_image(self) -> None:
        self.load_image(QApplication.clipboard().image())

    def load_image(self, image: QImage) -> None:
        if image.isNull():
            self.status.setText("沒有讀到圖片，請先截圖或選擇其他檔案")
            return
        self.status.setText("在截圖上拖曳，框選字幕的範圍")
        self.shot.set_image(image)

    def read_image(self, image: QImage) -> None:
        if self.busy:
            return
        self.busy = True
        self.status.setText("正在辨識文字，第一次使用會先下載約 46 MB 的辨識模型…")
        self.refresh()

        def finish(text: str) -> None:
            self.busy = False
            self.source.setPlainText(text)
            self.result.clear()
            self.refresh()
            if not text:
                self.status.setText("框選的範圍裡沒有讀到文字")
            elif self.running:
                self.translate()
            else:
                self.status.setText("已讀出日文，啟動模型後就能翻譯")

        pixels = to_bgr(image)
        self.submit(self.work, lambda: self.engine.recognize(pixels), finish, self.stop_busy)

    def stop_busy(self, error: Exception) -> None:
        self.busy = False
        server = self.engine.server
        if server and server.process.poll() is not None:  # 模型程式已經結束，讓使用者重新啟動
            self.running = None
        self.refresh()
        self.show_error(error)

    def translate(self) -> None:
        text = self.source.toPlainText().strip()
        if not text or not self.running or self.busy or self.loading:
            return
        self.busy = True
        self.status.setText("正在翻譯…")
        self.refresh()

        def finish(value: tuple[str, float]) -> None:
            self.busy = False
            self.result.setPlainText(value[0])
            self.status.setText(f"翻譯完成，{value[1]:.2f} 秒")
            self.refresh()

        self.submit(self.work, lambda: self.engine.translate(text), finish, self.stop_busy)

    def closeEvent(self, event) -> None:
        self.hide()
        self.cancel.set()
        self.engine.close()
        self.work.submit(self.engine.stop)
        self.work.shutdown(wait=True)
        self.network.shutdown(wait=False, cancel_futures=True)
        event.accept()


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    settings = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                         "GalGameTranslate", "gui")
    window = Window(settings)
    window.show()
    return app.exec()
