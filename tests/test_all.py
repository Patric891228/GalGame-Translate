import csv
import functools
import hashlib
import http.server
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from galgame_translate import bench_ocr, bench_translate, download, hardware
from galgame_translate.models import MODELS, recommend

ROOT = Path(__file__).parent.parent
FAKE = [sys.executable, str(Path(__file__).parent / "fake_llama_server.py")]


class HardwareTest(unittest.TestCase):
    def test_parse_nvidia_smi(self):
        gpus = hardware.parse_nvidia_smi(
            "NVIDIA GeForce RTX 4060 Ti, 8188, 7000, 591.10\nBroken, [N/A], [N/A], 1\n"
        )
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].name, "NVIDIA GeForce RTX 4060 Ti")
        self.assertAlmostEqual(gpus[0].vram_free_gb, 7.34, places=2)

    def test_detect_runs_here(self):
        self.assertGreater(hardware.detect().ram_total_gb, 0)


class RecommendTest(unittest.TestCase):
    def check(self, free, tier, key, placement):
        result = recommend(free, tier)
        self.assertEqual((result.model, result.placement), (MODELS[key], placement))

    def test_tiers(self):
        self.check(0, "balanced", "1.8b-q6", "cpu")
        self.check(3.5, "quality", "1.8b-q8", "gpu")
        self.check(2.5, "quality", "1.8b-q8", "partial")
        self.check(6, "balanced", "1.8b-q8", "gpu")
        self.check(6, "quality", "7b-q4", "partial")
        self.check(8, "balanced", "7b-q4", "gpu")
        self.check(15, "quality", "7b-q8", "gpu")

    def test_unknown_tier(self):
        with self.assertRaises(ValueError):
            recommend(8, "ultra")


class OcrTest(unittest.TestCase):
    def test_char_error_rate(self):
        self.assertEqual(bench_ocr.char_error_rate("こん にちは！", "こんにちは!"), 0)
        self.assertAlmostEqual(bench_ocr.char_error_rate("おはよう", "おはよ"), 0.25)
        self.assertEqual(bench_ocr.char_error_rate("あ", ""), 1)

    def test_parse_crop(self):
        self.assertEqual(bench_ocr.parse_crop("0,0.7,1,0.3"), (0, 0.7, 1, 0.3))
        for bad in ("0,0,1", "0,0.8,1,0.3", "0,0,0,1"):
            with self.assertRaises(ValueError):
                bench_ocr.parse_crop(bad)

    def test_load_crops(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(bench_ocr.load_crops(Path(tmp)), {})
            (Path(tmp) / "crops.json").write_text('{"a.png": "0,0.5,1,0.5"}', encoding="utf-8")
            self.assertEqual(bench_ocr.load_crops(Path(tmp)), {"a.png": (0, 0.5, 1, 0.5)})


class TranslateTest(unittest.TestCase):
    samples = ROOT / "samples" / "dialogue.json"

    def test_prompts(self):
        history = [("前の文", "前文")]
        hy = bench_translate.build_request(Path("Hy-MT2.gguf"), "本文", history, {"美咲": "美咲"})
        self.assertIn("繁体中文", hy["messages"][0]["content"])
        self.assertIn("前の文", hy["messages"][0]["content"])
        sakura = bench_translate.build_request(Path("Galtransl-v4.gguf"), "本文", history, {})
        self.assertEqual(sakura["messages"][0]["role"], "system")
        self.assertTrue(sakura["messages"][1]["content"].startswith("历史翻译：前文"))

    def test_glossary_only_includes_terms_in_text(self):
        glossary = {"美咲": "美咲", "ハルくん": "小春"}
        for name in ("Hy-MT2.gguf", "Galtransl-v4.gguf"):
            request = bench_translate.build_request(Path(name), "ハルくん、先輩だよ", [], glossary)
            prompt = request["messages"][-1]["content"]
            self.assertIn("小春", prompt)
            self.assertNotIn("美咲", prompt)

    def test_run_with_fake_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out" / "r.csv"
            rows = bench_translate.run(FAKE, [Path("Hy.gguf")], self.samples, 0, output)
            _, lines = bench_translate.load_samples(self.samples)
            self.assertEqual([r["translation"] for r in rows], [f"譯:{line}" for line in lines])
            with output.open(encoding="utf-8-sig", newline="") as file:
                self.assertEqual(len(list(csv.DictReader(file))), len(lines))

    def test_server_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "model load failed"):
                bench_translate.run(FAKE, [Path("broken.gguf")], self.samples, 0, Path(tmp) / "r.csv")


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.data = bytes(range(256)) * 10000
        (self.folder / "file.bin").write_bytes(self.data)
        handler = functools.partial(QuietHandler, directory=str(self.folder))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}/file.bin"
        self.target = self.folder / "models" / "got.bin"
        self.part = self.folder / "models" / "got.bin.part"
        self.cancel = threading.Event()

    def fetch(self, sha256=None):
        sha256 = sha256 or hashlib.sha256(self.data).hexdigest()
        download.fetch(self.url, self.target, len(self.data), sha256, self.seen.append, self.cancel)

    def test_download_and_resume(self):
        for existing in (b"", self.data[:1000], self.data):
            with self.subTest(existing=len(existing)):
                self.seen = []
                self.part.parent.mkdir(exist_ok=True)
                self.part.write_bytes(existing)
                self.fetch()
                self.assertEqual(self.target.read_bytes(), self.data)
                self.assertFalse(self.part.exists())

    def test_cancel_keeps_part_and_bad_file_is_removed(self):
        self.seen = []
        self.cancel.set()
        with self.assertRaises(download.Cancelled):
            self.fetch()
        self.assertFalse(self.target.exists())
        self.cancel.clear()
        with self.assertRaisesRegex(RuntimeError, "不正確"):
            self.fetch("0" * 64)
        self.assertFalse(self.target.exists() or self.part.exists())


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    """支援 Range 的檔案伺服器。"""

    def do_GET(self):
        data = Path(self.translate_path(self.path)).read_bytes()
        start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        try:
            self.wfile.write(data[start:])
        except ConnectionError:
            pass  # 用戶端取消

    def log_message(self, *_):
        pass


try:
    from galgame_translate import gui
except ImportError:
    gui = None


@unittest.skipUnless(gui, "沒有安裝 PySide6")
class GuiTest(unittest.TestCase):
    def test_start_translate_and_stop(self):
        from PySide6.QtCore import QPoint, QSettings, Qt
        from PySide6.QtGui import QImage
        from PySide6.QtTest import QTest

        app = gui.QApplication.instance() or gui.QApplication([])
        app.setStyleSheet(gui.STYLE)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        settings = QSettings(str(folder / "settings.ini"), QSettings.Format.IniFormat)
        settings.setValue("folder", str(folder))
        settings.setValue("model", "7b-q4")
        real = bench_translate.Server

        def server(_command, model, layers):
            return real(FAKE, model, layers)

        def wait(condition):
            deadline = time.monotonic() + 20
            while not condition() and time.monotonic() < deadline:
                QTest.qWait(20)
            self.assertTrue(condition(), window.status.text())

        with (mock.patch.object(bench_translate, "Server", server),
              mock.patch.object(download, "has_model", lambda *_: True),
              mock.patch.object(download, "find_server", lambda _: Path("x")),
              mock.patch.dict(bench_ocr.ENGINES, meiki=lambda: lambda image: f"字{image.shape}")):
            window = gui.Window(settings)
            window.show()
            self.assertEqual(window.action.text(), "啟動")
            self.assertFalse(window.translate_button.isEnabled())
            window.action.click()
            wait(lambda: window.running == "7b-q4")
            self.assertEqual(window.action.text(), "停止")
            window.source.setPlainText("おはよう")
            window.translate_button.click()
            wait(lambda: "完成" in window.status.text())
            self.assertEqual(window.result.toPlainText(), "譯:おはよう")

            image = QImage(1280, 720, QImage.Format.Format_RGB32)
            window.load_image(image)
            target = window.shot._target()
            button = Qt.MouseButton.LeftButton
            QTest.mousePress(window.shot, button, pos=target.center())
            QTest.mouseMove(window.shot, target.center() + QPoint(40, 20))
            QTest.mouseRelease(window.shot, button, pos=target.bottomRight())
            wait(lambda: window.result.toPlainText().startswith("譯:字"))

            process = window.engine.server.process
            window.action.click()
            wait(lambda: process.poll() is not None)
            window.action.click()
            wait(lambda: window.running)
            process = window.engine.server.process
            window.close()
            self.assertIsNotNone(process.poll())

    def test_to_bgr(self):
        from PySide6.QtGui import QColor, QImage

        image = QImage(3, 2, QImage.Format.Format_RGB32)
        image.fill(QColor(10, 20, 30))
        pixels = gui.to_bgr(image)
        self.assertEqual(pixels.shape, (2, 3, 3))
        self.assertEqual(pixels[1, 2].tolist(), [30, 20, 10])


if __name__ == "__main__":
    unittest.main()
