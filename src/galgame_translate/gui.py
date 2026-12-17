"""圖形介面：選模型、下載，並即時翻譯遊戲視窗。"""

import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from . import bench_translate, download, hardware, subtitle
from .live import Translator
from .models import MODELS, TIERS, recommend
from .overlay_window import Overlay

if sys.platform == "win32":
    from . import win32 as screen_api
else:
    screen_api = None  # 即時翻譯目前只支援 Windows

INTERVAL = 0.25  # 擷取間隔秒數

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


def to_image(pixels: np.ndarray) -> QImage:
    height, width = pixels.shape[:2]
    return QImage(pixels.data, width, height, width * 3, QImage.Format.Format_BGR888).copy()


def load_recognizer() -> Callable[[np.ndarray], subtitle.Subtitle | None]:
    from meikiocr import MeikiOCR

    return subtitle.recognizer(MeikiOCR())


class Engine:
    """翻譯引擎。除了 close，其餘方法都只在同一條背景執行緒呼叫。"""

    def __init__(self):
        self.server: bench_translate.Server | None = None
        self.model: Path | None = None
        self.closing = False
        self._translator: Translator | None = None

    def start(self, command: Path, model: Path) -> float:
        self.stop()
        if self.closing:
            raise download.Cancelled
        # auto：由 llama.cpp 依可用的顯示卡記憶體決定放多少層到 GPU
        self.server = bench_translate.Server([str(command)], model, "auto")
        self.model = model
        self._translator = Translator(self._request)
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

    def translate(self, text: str) -> tuple[str, float]:
        if self.server is None:
            raise RuntimeError("請先啟動翻譯模型")
        begin = time.perf_counter()
        return self._translator(text), time.perf_counter() - begin

    def _request(self, text: str, history: list[tuple[str, str]]) -> str:
        return self.server.chat(bench_translate.build_request(self.model, text, history, {}))

    def close(self) -> None:
        self.closing = True
        if self.server:
            self.server.process.kill()  # 讓等待中的背景工作立刻結束


class Live(threading.Thread):
    """持續擷取遊戲畫面並找出字幕，結果交給 report(圖片, 目前字幕, 新字幕)。"""

    def __init__(self, window: int, overlay: Overlay, report: Callable, failed: Callable):
        super().__init__(daemon=True)
        self.window = window
        self.overlay = overlay
        self.report = report
        self.failed = failed
        self.area: QRectF | None = None  # 手動指定的範圍，以畫面比例表示
        self.stopped = threading.Event()

    def run(self) -> None:
        try:
            recognize = load_recognizer()
            area, offset, watcher = None, (0, 0), subtitle.Watcher(recognize)
            while not self.stopped.wait(INTERVAL):
                if not screen_api.exists(self.window):
                    raise RuntimeError("遊戲視窗已經關閉")
                rect = screen_api.rect(self.window)
                if rect is None or not screen_api.is_active(self.window):
                    continue  # 被其他視窗蓋住時擷取會拿到錯的畫面
                pixels = screen_api.capture(rect)
                self._erase_overlay(pixels, rect)
                if not screen_api.is_active(self.window):
                    continue
                if area != self.area:
                    area, watcher = self.area, subtitle.Watcher(recognize)
                part = pixels
                if area is not None:
                    height, width = pixels.shape[:2]
                    offset = int(area.x() * width), int(area.y() * height)
                    part = np.ascontiguousarray(
                        pixels[offset[1]:int(area.bottom() * height) + 1,
                               offset[0]:int(area.right() * width) + 1])
                else:
                    offset = 0, 0
                new = watcher.feed(part)
                if not self.stopped.is_set():
                    self.report(to_image(pixels), _shift(watcher.current, offset), new)
        except Exception as error:
            if not self.stopped.is_set():
                self.failed(error)


    def _erase_overlay(self, pixels: np.ndarray, game: tuple[int, int, int, int]) -> None:
        """譯文被擷取到時先塗掉，否則會和字幕混在一起。"""
        handle = self.overlay.captured
        area = screen_api.rect(handle) if handle and screen_api.is_visible(handle) else None
        if area:
            left, top = max(0, area[0] - game[0]), max(0, area[1] - game[1])
            right, bottom = area[0] + area[2] - game[0], area[1] + area[3] - game[1]
            pixels[top:max(0, bottom), left:max(0, right)] = 0


def _shift(found: subtitle.Subtitle, offset: tuple[int, int]) -> subtitle.Subtitle:
    x, y = offset
    left, top, right, bottom = found.box
    return subtitle.Subtitle(found.text, (left + x, top + y, right + x, bottom + y))


class Preview(QWidget):
    """顯示擷取到的遊戲畫面與字幕位置，也可以拖曳指定範圍。"""

    selected = Signal(object)  # QRectF（畫面比例），None 代表恢復自動偵測

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("遊戲畫面")
        self.image = QImage()
        self.found = QRectF()  # 自動找到的字幕，以畫面比例表示
        self.area: QRectF | None = None
        self._origin: QPoint | None = None

    def show_frame(self, image: QImage, box: tuple[int, int, int, int]) -> None:
        left, top, right, bottom = box
        self.image = image
        self.found = QRectF(left / image.width(), top / image.height(),
                            (right - left) / image.width(), (bottom - top) / image.height())
        self.update()

    def _target(self) -> QRect:
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect(QPoint((self.width() - size.width()) // 2,
                            (self.height() - size.height()) // 2), size)

    def mousePressEvent(self, event) -> None:
        if not self.image.isNull() and event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()

    def mouseMoveEvent(self, event) -> None:
        if self._origin is None:
            return
        target = self._target()
        drawn = QRect(self._origin, event.position().toPoint()).normalized() & target
        self.area = None
        if drawn.width() >= 12 and drawn.height() >= 12:
            self.area = QRectF((drawn.x() - target.x()) / target.width(),
                               (drawn.y() - target.y()) / target.height(),
                               drawn.width() / target.width(), drawn.height() / target.height())
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._origin is None:
            return
        if event.position().toPoint() == self._origin:
            self.area = None
        self._origin = None
        self.selected.emit(self.area)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0F1118"))
        if self.image.isNull():
            painter.setPen(QColor("#A3A9BF"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "開始後會在這裡顯示遊戲畫面，並自動框出字幕")
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        target = self._target()
        painter.drawImage(target, self.image)
        for area, color in ((self.found, "#6FD6A8"), (self.area, "#F4A3BE")):
            if area is not None and not area.isEmpty():
                painter.setPen(QPen(QColor(color), 3))
                painter.drawRect(QRectF(
                    target.x() + area.x() * target.width(),
                    target.y() + area.y() * target.height(),
                    area.width() * target.width(), area.height() * target.height()))


class Window(QMainWindow):
    _done = Signal(object, object)
    _progress = Signal(str, float)
    _frame = Signal(object, object, object, object)
    _failed = Signal(object, object)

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
        self.live: Live | None = None
        self.want_live = False  # 模型準備好後要接著開始即時翻譯
        self.waiting = ""  # 還沒送去翻譯的最新字幕
        self.box = subtitle.GONE.box
        self.line = ""  # 譯文視窗目前顯示的內容
        self.overlay = Overlay(screen_api)
        saved = settings.value("folder", "")
        self.folder = Path(saved) if saved and Path(saved).is_dir() else app_folder()
        self._done.connect(lambda callback, value: callback(value))
        self._progress.connect(self.show_progress)
        self._frame.connect(self.on_frame)
        self._failed.connect(self.on_live_failed)
        self.build()
        self.refresh()
        self.list_windows()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.follow)
        self.timer.start(100)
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

        row = QHBoxLayout()
        self.games = QComboBox(accessibleName="遊戲視窗")
        self.games.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.live_button = QPushButton(objectName="primary")
        self.live_button.clicked.connect(self.toggle_live)
        row.addWidget(QLabel("遊戲視窗"))
        row.addWidget(self.games, 1)
        row.addWidget(self.live_button)
        root.addLayout(row)

        self.preview = Preview()
        self.preview.selected.connect(self.choose_area)
        root.addWidget(self.preview, 3)
        root.addWidget(QLabel("綠框是自動找到的字幕。找錯時，在畫面上拖曳指定範圍；點一下恢復自動。",
                              objectName="muted"))

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        self.source = QPlainTextEdit(objectName="source", accessibleName="日文原文")
        self.source.setPlaceholderText("遊戲字幕會自動出現在這裡，也可以直接輸入日文")
        self.source.textChanged.connect(self.refresh)
        self.result = QPlainTextEdit(objectName="result", accessibleName="中文譯文", readOnly=True)
        grid.addWidget(QLabel("日文原文"), 0, 0)
        grid.addWidget(QLabel("中文譯文"), 0, 1)
        grid.addWidget(self.source, 1, 0)
        grid.addWidget(self.result, 1, 1)
        root.addLayout(grid, 2)

        row = QHBoxLayout()
        self.status = QLabel(objectName="muted", wordWrap=True)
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
        active = self.live is not None
        self.live_button.setText("停止即時翻譯" if active or self.want_live else "開始即時翻譯")
        self.live_button.setEnabled(
            active or self.want_live or (screen_api is not None and self.games.count() > 0))
        self.games.setEnabled(not active and not self.want_live)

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
            self.stop_live()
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
            if error:
                self.want_live = False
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
            if self.want_live:
                self.start_live()
            self.refresh()

        def failed(error: Exception) -> None:
            self.loading = self.want_live = False
            self.refresh()
            self.show_error(error)

        self.status.setText("正在載入模型並暖機，可能需要一分鐘…")
        self.refresh()
        self.submit(self.work, lambda: self.engine.start(server, path), finish, failed)

    # 翻譯

    def list_windows(self) -> None:
        """最近使用的視窗排最前面，所以從遊戲切過來時會自動選到遊戲。"""
        if screen_api is None or self.live or self.want_live:
            return
        self.games.clear()
        for window in screen_api.windows():
            self.games.addItem(window.title, window.id)
        self.refresh()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self.list_windows()

    def toggle_live(self) -> None:
        if self.live:
            self.stop_live()
            self.status.setText("已停止即時翻譯")
        elif self.want_live:
            self.want_live = False  # 模型仍會準備好，只是不接著開始
        elif self.running == self.models.currentData():
            self.start_live()
        else:
            self.want_live = True
            if not self.downloading and not self.loading:
                self.on_action()
        self.refresh()

    def start_live(self) -> None:
        self.want_live = False
        self.waiting = self.line = ""
        self.box = subtitle.GONE.box
        live = Live(
            self.games.currentData(), self.overlay,
            lambda *frame: self._frame.emit(live, *frame),
            lambda error: self._failed.emit(live, error))
        live.area = self.preview.area
        self.live = live
        self.status.setText("請切回遊戲，會自動找出字幕並翻譯。第一次會先下載約 46 MB 的辨識模型")
        live.start()
        self.refresh()

    def stop_live(self) -> None:
        self.want_live = False
        if self.live:
            self.live.stopped.set()
            self.live = None
        self.waiting = self.line = ""
        self.overlay.hide()
        self.refresh()

    def on_live_failed(self, live: Live, error: Exception) -> None:
        if live is self.live:
            self.stop_live()
            self.show_error(error)

    def choose_area(self, area: QRectF | None) -> None:
        if self.live:
            self.live.area = area

    def on_frame(self, live: Live, image: QImage, current, new) -> None:
        if live is not self.live:
            return
        self.preview.show_frame(image, current.box)
        if current.text:
            self.box = current.box
        if new is None:
            return
        self.waiting = new.text
        self.line = "…" if new.text else ""
        if new.text:
            self.source.setPlainText(new.text)
            self.result.clear()
            self.translate()

    def follow(self) -> None:
        """譯文跟著遊戲視窗移動，切到其他程式時隱藏。"""
        rect = None
        if self.live and self.line and screen_api.is_active(self.live.window):
            rect = screen_api.rect(self.live.window)
        if rect:
            self.overlay.show_text(self.line, rect, self.box)
        else:
            self.overlay.hide()

    def stop_busy(self, error: Exception) -> None:
        self.busy = False
        server = self.engine.server
        if server and server.process.poll() is not None:  # 模型程式已經結束，讓使用者重新啟動
            self.running = None
        self.stop_live()
        self.show_error(error)

    def translate(self) -> None:
        text = self.source.toPlainText().strip()
        if not text or not self.running or self.busy or self.loading:
            return
        self.busy = True
        self.waiting = ""
        self.refresh()

        def finish(value: tuple[str, float]) -> None:
            self.busy = False
            if self.source.toPlainText().strip() == text:
                self.result.setPlainText(value[0])
                self.status.setText(f"翻譯完成，{value[1]:.2f} 秒")
                if self.line:
                    self.line = value[0]
            self.refresh()
            if self.waiting:  # 翻譯期間字幕又換了，直接翻最新的一句
                self.translate()

        self.submit(self.work, lambda: self.engine.translate(text), finish, self.stop_busy)

    def closeEvent(self, event) -> None:
        self.stop_live()
        self.hide()
        self.overlay.close()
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
