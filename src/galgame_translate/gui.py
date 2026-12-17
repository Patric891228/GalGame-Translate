"""圖形介面：選擇遊戲與翻譯品質，並即時翻譯遊戲中的字幕與選項。"""

import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMenu, QMessageBox, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from . import download, hardware, theme
from .models import MODELS, TIERS, recommend
from .overlay_window import Overlay, split_speaker
from .session import Area, Engine, Live, screen_api
from .subtitle import Scene, Update


def app_folder() -> Path:
    return Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()


def to_image(pixels: np.ndarray) -> QImage:
    height, width = pixels.shape[:2]
    return QImage(pixels.data, width, height, width * 3, QImage.Format.Format_BGR888).copy()


@dataclass
class Line:
    """遊戲中的一段文字與它的譯文。"""

    source: str
    box: tuple[int, int, int, int] | None = None
    result: str = ""


class Combo(QComboBox):
    """自行畫箭頭，避免系統樣式的方塊。"""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(theme.DIM), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                            Qt.PenJoinStyle.RoundJoin))
        x, y = self.width() - 22, self.height() / 2
        painter.drawPolyline([QPointF(x - 5, y - 2), QPointF(x, y + 3), QPointF(x + 5, y - 2)])


class TextBox(QWidget):
    """仿照遊戲的對話框：人名牌、譯文與日文原文。"""

    TAB = 34  # 人名牌高度，有一半壓在框線上

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.name = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, self.TAB + 4, 30, 14)
        layout.setSpacing(4)
        self.translation = QLabel(objectName="translation", wordWrap=True)
        self.translation.setFont(theme.font(24))
        self.translation.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.translation.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.translation.setMinimumHeight(1)
        self.source = QLineEdit(objectName="source", accessibleName="日文原文")
        self.source.setPlaceholderText("也可以在這裡輸入日文，按 Enter 翻譯")
        layout.addWidget(self.translation, 1)
        layout.addWidget(self.source)

    def show_text(self, text: str, name: str | None = None) -> None:
        speaker, body = split_speaker(text) if name is None else (name, text)
        self.name = speaker
        long = len(body) > 60 or body.count("\n") > 1
        size = 18 if long else 24
        self.translation.setStyleSheet(f"font-size: {size}px")
        self.translation.setText(body)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        body = QRectF(self.rect()).adjusted(1, self.TAB / 2, -1, -1)
        painter.setPen(QPen(QColor(255, 255, 255, 60), 1.5))
        painter.setBrush(QColor(27, 21, 52, 238))
        painter.drawRoundedRect(body, 18, 18)
        if self.name:
            font = theme.font(16)
            painter.setFont(font)
            width = painter.fontMetrics().horizontalAdvance(self.name) + 40
            tab = QRectF(22, 0, width, self.TAB)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.SAKURA))
            painter.drawRoundedRect(tab, self.TAB / 2, self.TAB / 2)
            painter.setPen(QColor(theme.INK))
            painter.drawText(tab, Qt.AlignmentFlag.AlignCenter, self.name)


class Stage(QWidget):
    """畫面主體：開始前是黃昏的頂樓，開始後顯示遊戲畫面，也可以拖曳指定範圍。"""

    selected = Signal(object)  # Area，None 代表恢復自動尋找
    BOX_HEIGHT = 178

    def __init__(self):
        super().__init__()
        self.setMinimumSize(640, 330)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("遊戲畫面")
        self.image = QImage()
        self.boxes: list[tuple[int, int, int, int]] = []
        self.area: Area | None = None
        self.state, self.color = "", theme.DIM
        self.text_box = TextBox(self)
        self._origin: QPoint | None = None

    def set_state(self, text: str, color: str) -> None:
        if (text, color) != (self.state, self.color):
            self.state, self.color = text, color
            self.update()

    def show_frame(self, image: QImage, scene: Scene) -> None:
        self.image = image
        self.boxes = [item.box for item in (scene.subtitle, *scene.choices) if item]
        self.update()

    def clear(self) -> None:
        self.image, self.boxes = QImage(), []
        self.update()

    def resizeEvent(self, _event) -> None:
        self.text_box.setGeometry(
            24, self.height() - self.BOX_HEIGHT - 18, self.width() - 48, self.BOX_HEIGHT)

    def _target(self) -> QRect:
        room = QRect(24, 18, self.width() - 48, self.height() - self.BOX_HEIGHT - 44)
        size = self.image.size().scaled(room.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect(QPoint(room.center().x() - size.width() // 2, room.top()), size)

    def mousePressEvent(self, event) -> None:
        point = event.position().toPoint()
        if (not self.image.isNull() and event.button() == Qt.MouseButton.LeftButton
                and self._target().contains(point)):
            self._origin = point

    def mouseMoveEvent(self, event) -> None:
        if self._origin is None:
            return
        target = self._target()
        drawn = QRect(self._origin, event.position().toPoint()).normalized() & target
        self.area = None
        if drawn.width() >= 12 and drawn.height() >= 12:
            left, top = drawn.x() - target.x(), drawn.y() - target.y()
            self.area = (left / target.width(), top / target.height(),
                         min(1.0, (left + drawn.width()) / target.width()),
                         min(1.0, (top + drawn.height()) / target.height()))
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
        theme.paint_dusk(painter, self.rect())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if not self.image.isNull():
            painter.fillRect(self.rect(), QColor(21, 17, 38, 150))
            target = self._target()
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(target), 10, 10)
            painter.save()
            painter.setClipPath(clip)
            painter.drawImage(target, self.image)
            painter.restore()
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for box in self.boxes:
                painter.setPen(QPen(QColor(theme.LEAF), 2))
                self._outline(painter, target, (
                    box[0] / self.image.width(), box[1] / self.image.height(),
                    box[2] / self.image.width(), box[3] / self.image.height()))
            if self.area:
                painter.setPen(QPen(QColor(theme.SAKURA), 2, Qt.PenStyle.DashLine))
                self._outline(painter, target, self.area)
        if self.state:
            painter.setFont(theme.font(14))
            width = painter.fontMetrics().horizontalAdvance(self.state) + 44
            pill = QRectF(self.width() - width - 36, 30, width, 32)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(21, 17, 38, 205))
            painter.drawRoundedRect(pill, 16, 16)
            painter.setBrush(QColor(self.color))
            painter.drawEllipse(QPointF(pill.left() + 18, pill.center().y()), 4, 4)
            painter.setPen(QColor(theme.TEXT))
            painter.drawText(pill.adjusted(30, 0, -10, 0), Qt.AlignmentFlag.AlignVCenter, self.state)

    @staticmethod
    def _outline(painter: QPainter, target: QRect, area: Area) -> None:
        painter.drawRoundedRect(QRectF(
            target.x() + area[0] * target.width() - 4, target.y() + area[1] * target.height() - 3,
            (area[2] - area[0]) * target.width() + 8, (area[3] - area[1]) * target.height() + 6),
            5, 5)


class Progress(QWidget):
    """貼在控制列上緣的細進度條。"""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(4)
        self.ratio = 0.0

    def set_ratio(self, ratio: float) -> None:
        self.ratio = ratio
        self.update()

    def paintEvent(self, _event) -> None:
        if self.ratio:
            painter = QPainter(self)
            painter.fillRect(QRectF(0, 0, self.width() * self.ratio, 4), QColor(theme.SAKURA))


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
        self.after: Callable | None = None  # 模型準備好之後要做的事
        self.live: Live | None = None
        self.line: Line | None = None
        self.choices: list[Line] = []
        self.overlay = Overlay(screen_api, settings.value("shared", True, type=bool))
        self.hardware = "正在偵測硬體"
        self.tier_models = {tier: recommend(0, tier).model.key for tier in TIERS}
        self.selected = str(settings.value("model", ""))
        self.chosen = self.selected in MODELS  # 使用者選過模型，就不再套用建議
        if not self.chosen:
            self.selected = self.tier_models["balanced"]
        saved = settings.value("folder", "")
        self.folder = Path(saved) if saved and Path(saved).is_dir() else app_folder()

        self._done.connect(lambda callback, value: callback(value))
        self._progress.connect(self.show_progress)
        self._frame.connect(self.on_frame)
        self._failed.connect(self.on_live_failed)
        self.build()
        self.welcome()
        self.list_windows()
        self.refresh()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.follow)
        self.timer.start(100)
        self.submit(self.network, hardware.detect, self.show_hardware, lambda _: None)

    # 版面

    def build(self) -> None:
        self.setWindowTitle("GalGame 翻譯器")
        self.setWindowIcon(theme.icon())
        screen = self.screen().availableGeometry()  # 小螢幕或放大顯示時，避免按鈕落在畫面外
        self.resize(min(1080, screen.width() - 40), min(740, screen.height() - 60))
        page = QWidget(objectName="page")
        self.setCentralWidget(page)
        root = QVBoxLayout(page)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.stage = Stage()
        self.stage.selected.connect(self.choose_area)
        self.source = self.stage.text_box.source
        self.source.returnPressed.connect(self.translate_typed)
        root.addWidget(self.stage, 1)
        self.bar = Progress()
        root.addWidget(self.bar)

        row = QHBoxLayout()
        row.setContentsMargins(24, 14, 24, 6)
        row.setSpacing(10)
        self.games = Combo(accessibleName="遊戲視窗")
        self.games.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.games.setPlaceholderText("先開啟遊戲，再回到這裡")
        row.addWidget(self.games, 1)
        tiers = QFrame(objectName="tiers")
        inner = QHBoxLayout(tiers)
        inner.setContentsMargins(4, 4, 4, 4)
        inner.setSpacing(2)
        self.tiers = QButtonGroup(self)
        self.tier_buttons: dict[str, QPushButton] = {}
        for tier, label in TIERS.items():
            button = QPushButton(label, checkable=True)
            button.setProperty("tier", True)
            button.clicked.connect(lambda _, tier=tier: self.select(self.tier_models[tier]))
            self.tiers.addButton(button)
            self.tier_buttons[tier] = button
            inner.addWidget(button)
        row.addWidget(tiers)
        self.more = QPushButton("⋯", objectName="more", accessibleName="更多選項")
        self.more.setFixedSize(QSize(48, 46))
        self.menu = QMenu(self.more)
        self.menu.aboutToShow.connect(self.fill_menu)
        self.more.setMenu(self.menu)
        row.addWidget(self.more)
        self.primary = QPushButton(objectName="primary")
        self.primary.clicked.connect(self.toggle)
        row.addWidget(self.primary)
        root.addLayout(row)
        self.note = QLabel(objectName="note")
        self.note.setContentsMargins(26, 0, 24, 14)
        root.addWidget(self.note)
        self.primary.setFocus()

    def welcome(self) -> None:
        self.stage.text_box.show_text(
            "先開啟遊戲，再按「開始翻譯」。切回遊戲後，中文會出現在字幕和選項旁邊。", "")

    def fill_menu(self) -> None:
        self.menu.clear()
        models = self.menu.addMenu("指定翻譯模型")
        for model in MODELS.values():
            state = "已下載" if download.has_model(self.folder, model) else f"{model.size_gb:.1f} GB"
            action = models.addAction(f"{model.filename.removesuffix('.gguf')}（{state}）")
            action.setCheckable(True)
            action.setChecked(model.key == self.selected)
            action.triggered.connect(lambda _, key=model.key: self.select(key))
        folder = self.menu.addAction("模型位置…", self.choose_folder)
        folder.setEnabled(not self.downloading and not self.loading)
        self.menu.addSeparator()
        area = self.menu.addAction("恢復自動尋找字幕", self.clear_area)
        area.setEnabled(self.stage.area is not None)
        shared = self.menu.addAction("分享螢幕時顯示譯文")
        shared.setCheckable(True)
        shared.setChecked(self.overlay.shared)
        shared.triggered.connect(self.set_shared)
        unload = self.menu.addAction("釋放模型占用的記憶體", self.unload)
        unload.setEnabled(self.running is not None and not self.live and not self.loading)

    def set_shared(self, shared: bool) -> None:
        self.settings.setValue("shared", shared)
        self.overlay.set_shared(shared)

    def refresh(self) -> None:
        model = MODELS[self.selected]
        self.tiers.setExclusive(False)
        for tier, button in self.tier_buttons.items():
            button.setChecked(self.tier_models[tier] == self.selected)
        self.tiers.setExclusive(True)
        active = self.live is not None or self.after is not None
        self.primary.setText("停止翻譯" if active else "開始翻譯")
        if self.primary.property("active") != active:
            self.primary.setProperty("active", active)
            self.primary.style().unpolish(self.primary)
            self.primary.style().polish(self.primary)
        self.primary.setEnabled(active or (screen_api is not None and self.games.count() > 0))
        self.games.setEnabled(not active)
        if download.has_model(self.folder, model):
            state = "已下載"
        else:
            state = f"開始時會下載 {model.size_gb:.1f} GB"
        self.note.setText(
            f"{self.hardware}　　翻譯模型 {model.filename.removesuffix('.gguf')}，{state}")
        if self.downloading:
            return  # 由 show_progress 更新
        if self.loading:
            self.stage.set_state("正在載入模型", theme.SUNSET)
        elif self.live and self.busy:
            self.stage.set_state("翻譯中", theme.SUNSET)
        elif self.live and self.stage.image.isNull():
            self.stage.set_state("請切回遊戲", theme.SUNSET)
        elif self.live:
            self.stage.set_state("即時翻譯中", theme.LEAF)
        else:
            self.stage.set_state("", theme.DIM)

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
        self.stage.text_box.show_text(first or type(error).__name__, "發生問題")
        if rest:
            box = QMessageBox(QMessageBox.Icon.Warning, "發生問題", first, parent=self)
            box.setDetailedText(rest)
            box.open()

    def show_hardware(self, hw: hardware.Hardware) -> None:
        gpu = hw.best_gpu
        free = gpu.vram_free_gb if gpu else 0.0
        self.hardware = (f"{gpu.name}，可用 {free:.1f} / {gpu.vram_total_gb:.1f} GB" if gpu
                         else "沒有偵測到 NVIDIA 顯示卡，會用其他方式執行")
        self.tier_models = {tier: recommend(free, tier).model.key for tier in TIERS}
        if not self.chosen and not self.after and not self.running:
            self.selected = self.tier_models["balanced"]
        self.refresh()

    # 模型

    def select(self, key: str) -> None:
        """換模型。翻譯進行中就先用原本的模型，準備好再接手。"""
        self.selected, self.chosen = key, True
        self.settings.setValue("model", key)
        if self.live or self.after:
            if self.downloading:
                self.cancel.set()  # 結束後會改為準備新選的模型
            else:
                self.prepare()
        self.refresh()

    def choose_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "選擇裡面有 models 與 llama 的資料夾", str(self.folder))
        if not chosen:
            return
        folder = Path(chosen)
        self.folder = folder.parent if folder.name.lower() == "models" else folder
        self.settings.setValue("folder", str(self.folder))
        self.refresh()

    def unload(self) -> None:
        self.running = None
        self.submit(self.work, self.engine.stop, lambda _: self.refresh())

    def ensure(self, after: Callable) -> None:
        """模型準備好之後執行 after。"""
        self.after = after
        self.prepare()

    def prepare(self) -> None:
        if self.downloading or self.loading:
            return
        model = MODELS[self.selected]
        if self.running == model.key:
            after, self.after = self.after, None
            if after:
                after()
            self.pump()
        elif download.has_model(self.folder, model) and download.find_server(self.folder):
            self.start_model(model)
        else:
            self.download_model(model)
        self.refresh()

    def download_model(self, model) -> None:
        self.downloading = True
        self.cancel.clear()
        folder = self.folder

        def report(label: str, size: int) -> Callable[[int], None]:
            return lambda done: self._progress.emit(
                f"下載{label} {done / 1e9:.2f} / {size / 1e9:.2f} GB", done / size)

        def work() -> None:
            if not download.find_server(folder):
                download.install_server(
                    folder, report("執行程式", download.LLAMA_SIZE), self.cancel)
            if not download.has_model(folder, model):
                download.fetch(model.url, download.model_path(folder, model), model.size,
                               model.sha256, report("模型", model.size), self.cancel)

        def finish(error: Exception | None) -> None:
            self.downloading = False
            self.bar.set_ratio(0)
            if error and not isinstance(error, download.Cancelled):
                self.stop()
                self.show_error(error)
            elif self.live or self.after:
                self.prepare()
            self.refresh()

        self.stage.set_state("準備下載", theme.SUNSET)
        self.submit(self.network, work, finish, finish)

    def show_progress(self, text: str, ratio: float) -> None:
        if self.downloading:
            self.stage.set_state(text, theme.SUNSET)
            self.bar.set_ratio(ratio)

    def start_model(self, model) -> None:
        self.loading, self.running = True, None
        server, path = download.find_server(self.folder), download.model_path(self.folder, model)

        def finish(_seconds: float) -> None:
            self.loading, self.running = False, model.key
            if self.live or self.after:
                self.prepare()  # 載入期間可能又換了模型
            self.refresh()

        def failed(error: Exception) -> None:
            self.loading = False
            self.stop()
            self.show_error(error)

        self.submit(self.work, lambda: self.engine.start(server, path), finish, failed)

    # 即時翻譯

    def list_windows(self) -> None:
        """最近使用的視窗排最前面，所以從遊戲切過來時會自動選到遊戲。"""
        if screen_api is None or self.live or self.after:
            return
        self.games.clear()
        for window in screen_api.windows():
            self.games.addItem(window.title, window.id)
        self.games.setCurrentIndex(0 if self.games.count() else -1)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self.list_windows()
            self.refresh()

    def toggle(self) -> None:
        if self.live or self.after:
            self.stop()
            self.cancel.set()
            self.welcome()
        else:
            self.ensure(self.start_live)
        self.refresh()

    def start_live(self) -> None:
        self.line, self.choices = None, []
        live = Live(
            self.games.currentData(), self.overlay.captured,
            lambda *frame: self._frame.emit(live, *frame),
            lambda error: self._failed.emit(live, error))
        live.area = self.stage.area
        self.live = live
        self.stage.text_box.show_text(
            "請切回遊戲，字幕出現後會自動翻譯。第一次會先下載約 46 MB 的文字辨識模型。", "")
        live.start()

    def stop(self) -> None:
        self.after = None
        if self.live:
            self.live.stopped.set()
            self.live = None
        self.line, self.choices = None, []
        self.overlay.hide()
        self.stage.clear()
        self.refresh()

    def on_live_failed(self, live: Live, error: Exception) -> None:
        if live is self.live:
            self.stop()
            self.show_error(error)

    def choose_area(self, area: Area | None) -> None:
        if self.live:
            self.live.area = area

    def clear_area(self) -> None:
        self.stage.area = None
        self.choose_area(None)
        self.stage.update()

    def on_frame(self, live: Live, pixels: np.ndarray, scene: Scene, update: Update) -> None:
        if live is not self.live:
            return
        self.stage.show_frame(to_image(pixels), scene)
        if scene.subtitle and self.line and not update.subtitle:
            self.line.box = scene.subtitle.box
        if update.subtitle:
            text = update.subtitle.text
            self.line = Line(text, update.subtitle.box) if text else None
            if text:
                self.source.setText(text)
        if update.choices is not None:
            self.choices = [Line(choice.text, choice.box) for choice in update.choices]
        elif len(scene.choices) == len(self.choices):
            for line, choice in zip(self.choices, scene.choices):
                line.box = choice.box
        self.pump()
        self.refresh()

    def translate_typed(self) -> None:
        text = self.source.text().strip()
        if text:
            self.line = Line(text, self.line.box if self.live and self.line else None)
            self.stage.text_box.show_text("…", "")
            self.ensure(self.pump)

    def pump(self) -> None:
        """依序翻譯還沒有譯文的字幕與選項。翻譯期間換頁的話，只翻最新的。"""
        if self.busy or self.loading or not self.running:
            return
        line = self.line if self.line and not self.line.result else next(
            (choice for choice in self.choices if not choice.result), None)
        if line is None:
            return
        is_choice = line is not self.line
        self.busy = True
        self.refresh()

        def finish(value: tuple[str, float]) -> None:
            self.busy = False
            line.result = value[0] or "…"
            if line is self.line:
                self.stage.text_box.show_text(line.result)
            elif any(line is choice for choice in self.choices):
                self.stage.text_box.show_text(
                    "\n".join(choice.result or "…" for choice in self.choices), "選項")
            self.pump()
            self.refresh()

        def failed(error: Exception) -> None:
            self.busy = False
            if self.loading:  # 正在換模型，準備好會重新翻譯
                return
            if not self.engine.alive():
                self.running = None
            self.stop()
            self.show_error(error)

        self.submit(
            self.work, lambda: self.engine.translate(line.source, is_choice), finish, failed)

    def follow(self) -> None:
        """譯文跟著遊戲視窗移動，切到其他程式時隱藏。"""
        rect = None
        if self.live and screen_api.is_active(self.live.window):
            rect = screen_api.rect(self.live.window)
        if not rect:
            self.overlay.hide()
            return
        line = (self.line.result or "…", self.line.box) if self.line and self.line.box else None
        self.overlay.show(
            rect, line, [(choice.result or "…", choice.box) for choice in self.choices])

    def closeEvent(self, event) -> None:
        self.stop()
        self.hide()
        self.overlay.close()
        self.cancel.set()
        self.engine.close()
        self.work.submit(self.engine.stop)
        self.work.shutdown(wait=True)
        self.network.shutdown(wait=False, cancel_futures=True)
        event.accept()


def prepare_app() -> QApplication:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    theme.load_font()
    app.setFont(theme.font(15))
    app.setStyleSheet(theme.STYLE)
    return app


def main() -> int:
    app = prepare_app()
    settings = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                         "GalGameTranslate", "gui")
    window = Window(settings)
    window.show()
    return app.exec()
