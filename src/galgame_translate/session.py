"""在背景執行的工作：翻譯引擎，以及持續擷取遊戲畫面。"""

import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import bench_translate, download, subtitle
from .live import Translator

if sys.platform == "win32":
    from . import win32 as screen_api
else:
    screen_api = None  # 即時翻譯目前只支援 Windows

INTERVAL = 0.25  # 擷取間隔秒數
Area = tuple[float, float, float, float]  # 左, 上, 右, 下（畫面比例）


def load_recognizer() -> Callable[[np.ndarray], subtitle.Scene]:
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

    def translate(self, text: str, choice: bool = False) -> tuple[str, float]:
        if self.server is None:
            raise RuntimeError("翻譯模型沒有在執行，請按「開始翻譯」")
        begin = time.perf_counter()
        result = self._translator.choice(text) if choice else self._translator(text)
        return result, time.perf_counter() - begin

    def _request(self, text: str, history: list[tuple[str, str]]) -> str:
        return self.server.chat(bench_translate.build_request(self.model, text, history, {}))

    def alive(self) -> bool:
        return self.server is not None and self.server.process.poll() is None

    def close(self) -> None:
        self.closing = True
        if self.server:
            self.server.process.kill()  # 讓等待中的背景工作立刻結束


class Live(threading.Thread):
    """持續擷取遊戲畫面並找出文字，結果交給 report(畫面, 目前的文字, 變化)。"""

    def __init__(self, window: int, captured: Callable[[], list[int]],
                 report: Callable, failed: Callable):
        super().__init__(daemon=True)
        self.window = window
        self.captured = captured  # 會被擷取到的譯文視窗
        self.report = report
        self.failed = failed
        self.area: Area | None = None  # 手動指定的範圍
        self.stopped = threading.Event()

    def run(self) -> None:
        try:
            recognize = load_recognizer()
            area, watcher = None, subtitle.Watcher(recognize)
            while not self.stopped.wait(INTERVAL):
                if not screen_api.exists(self.window):
                    raise RuntimeError("遊戲視窗已經關閉")
                rect = screen_api.rect(self.window)
                if rect is None or not screen_api.is_active(self.window):
                    continue  # 被其他視窗蓋住時擷取會拿到錯的畫面
                labels = self._overlays()
                pixels = screen_api.capture(rect)
                if not screen_api.is_active(self.window):
                    continue
                shown = pixels.copy()  # 預覽保留原樣，只有辨識用的畫面要塗掉譯文
                # 擷取前後都量一次，避免譯文剛好在移動
                _erase(pixels, rect, labels + self._overlays())
                if area != self.area:
                    area, watcher = self.area, subtitle.Watcher(recognize)
                part, offset = pixels, (0, 0)
                if area is not None:
                    height, width = pixels.shape[:2]
                    offset = int(area[0] * width), int(area[1] * height)
                    part = np.ascontiguousarray(
                        pixels[offset[1]:int(area[3] * height) + 1,
                               offset[0]:int(area[2] * width) + 1])
                update = watcher.feed(part)
                if not self.stopped.is_set():
                    self.report(shown, _shift(watcher.current, offset), update)
        except Exception as error:
            if not self.stopped.is_set():
                self.failed(error)

    def _overlays(self) -> list[tuple[int, int, int, int]]:
        """會被擷取到的譯文視窗位置（左上寬高）。"""
        areas = (screen_api.rect(handle) for handle in self.captured()
                 if screen_api.is_visible(handle))
        return [area for area in areas if area]


def _erase(pixels: np.ndarray, game: tuple[int, int, int, int],
           areas: list[tuple[int, int, int, int]]) -> None:
    """塗掉譯文，否則會和遊戲文字混在一起。"""
    for x, y, width, height in areas:
        left, top = max(0, x - game[0]), max(0, y - game[1])
        right, bottom = max(0, x + width - game[0]), max(0, y + height - game[1])
        pixels[top:bottom, left:right] = 0


def _shift(scene: subtitle.Scene, offset: tuple[int, int]) -> subtitle.Scene:
    x, y = offset

    def move(item: subtitle.Subtitle) -> subtitle.Subtitle:
        left, top, right, bottom = item.box
        return subtitle.Subtitle(item.text, (left + x, top + y, right + x, bottom + y))

    return subtitle.Scene(
        scene.subtitle and move(scene.subtitle), tuple(map(move, scene.choices)))
