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

import numpy as np

from galgame_translate import bench_ocr, bench_translate, download, hardware, subtitle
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


def ocr_line(text, left, top, size):
    """模擬 MeikiOCR 的一行結果。"""
    chars = [{"char": c, "bbox": [left + i * size, top, left + (i + 1) * size, top + size]}
             for i, c in enumerate(text)]
    return {"text": text, "chars": chars, "is_vertical": False}


def scene(text, *choices):
    return subtitle.Scene(
        subtitle.Subtitle(text, (100, 500, 700, 560)) if text else None,
        tuple(subtitle.Subtitle(choice, (500, 100 + i * 80, 700, 130 + i * 80))
              for i, choice in enumerate(choices)))


class SubtitleTest(unittest.TestCase):
    def find(self, *lines):
        return subtitle.find(subtitle.to_lines([ocr_line(*line) for line in lines]), 1920)

    def test_picks_dialogue_and_speaker(self):
        found = self.find(
            ("クイックセーブ", 1700, 1040, 18), ("Auto", 1700, 900, 30),
            ("美咲", 300, 770, 36), ("今日は、一緒に帰ろうって", 300, 850, 44),
            ("言ったよね？」", 300, 910, 44)).subtitle
        self.assertEqual(found.text, "美咲「今日は、一緒に帰ろうって言ったよね？」")
        self.assertEqual(found.box, (300, 770, 828, 954))

    def test_short_line_beats_name_and_menu(self):
        found = self.find(("アトリ", 200, 490, 26), ("「ハイ！」", 250, 550, 20),
                          ("設定", 1200, 690, 20)).subtitle
        self.assertEqual(found.text, "アトリ「ハイ！」")

    def test_ignores_screens_without_japanese(self):
        self.assertEqual(self.find(("NEW GAME", 300, 300, 40), ("設定", 300, 400, 40)),
                         subtitle.Scene())

    def test_choices_with_and_without_dialogue(self):
        choices = [("一緒に帰る", 860, 300, 40), ("先に帰ってもらう", 800, 420, 40),
                   ("教室に残る", 860, 540, 40)]
        dialogue = [("美咲", 300, 770, 36), ("「今日はどうする？」", 300, 850, 44)]
        texts = [choice[0] for choice in choices]
        scene = self.find(*choices, *dialogue, ("オート", 1750, 1000, 24))
        self.assertEqual([choice.text for choice in scene.choices], texts)
        self.assertEqual(scene.subtitle.text, "美咲「今日はどうする？」")
        scene = self.find(*choices, ("オート", 1750, 1000, 24))
        self.assertEqual([choice.text for choice in scene.choices], texts)
        self.assertIsNone(scene.subtitle)

    def test_paragraph_is_not_choices(self):
        scene = self.find(*((f"これは長い文章の{i}行目で", 600, 200 + i * 70, 44) for i in range(4)))
        self.assertEqual(scene.choices, ())
        self.assertEqual(scene.subtitle.text.count("行目"), 4)

    def test_watcher_reports_each_finished_line_once(self):
        """畫面左上角的像素值代表目前顯示的字幕。"""
        lines = {0: "", 50: "おは", 100: "おはよう、美咲。", 200: "また明日、学校でね。"}
        calls = []

        def recognize(image):
            calls.append(1)
            text = lines[int(image[0, 0, 0])]
            return scene(text)

        watcher = subtitle.Watcher(recognize)
        seen = []
        for value in [0, 0, 0, 50, 100, 100, 100, 100, 200, 200, 200] + [0] * 6:
            new = watcher.feed(np.full((600, 800, 3), value, np.uint8)).subtitle
            if new is not None:
                seen.append(new.text)
        self.assertEqual(seen, ["おはよう、美咲。", "また明日、学校でね。", ""])
        self.assertLess(len(calls), 8)

    def test_watcher_keeps_last_character(self):
        line = "やっぱり、今日は一緒に帰ろうか？"
        texts = iter([line[:-2], line[:-1], line, line])
        watcher = subtitle.Watcher(lambda _: scene(next(texts)))
        seen = [watcher.feed(np.full((600, 800, 3), shade, np.uint8)).subtitle
                for shade in (0, 50, 100, 150)]
        self.assertEqual([new.text for new in seen if new], [line])

    def test_watcher_reports_choices_once_and_when_gone(self):
        shown = scene("どうする？", "はい", "いいえ")
        scenes = {0: scene("どうする？"), 100: shown, 200: scene("")}
        watcher = subtitle.Watcher(lambda image: scenes[int(image[0, 0, 0])])
        seen = []
        for value in [0] * 3 + [100] * 6 + [200] * 6:
            update = watcher.feed(np.full((600, 800, 3), value, np.uint8))
            if update.choices is not None:
                seen.append([choice.text for choice in update.choices])
        self.assertEqual(seen, [["はい", "いいえ"], []])

    def test_similar_text_is_not_translated_again(self):
        self.assertTrue(subtitle._similar("今日は一緒に帰ろうって言ったよね？", "今日は一緒に帰ろうって言ったよね"))
        self.assertFalse(subtitle._similar("はい。", "はい"))


try:
    from galgame_translate import gui, session
except ImportError:
    gui = None


@unittest.skipUnless(gui, "沒有安裝 PySide6")
class GuiTest(unittest.TestCase):
    def test_live_translation(self):
        from PySide6.QtCore import QSettings
        from PySide6.QtTest import QTest

        gui.prepare_app()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        settings = QSettings(str(folder / "settings.ini"), QSettings.Format.IniFormat)
        settings.setValue("folder", str(folder))
        settings.setValue("model", "7b-q4")
        real = bench_translate.Server
        game = FakeGame()

        def recognize(image):
            game.shapes.append(image.shape)
            return game.scene

        def wait(condition):
            deadline = time.monotonic() + 20
            while not condition() and time.monotonic() < deadline:
                QTest.qWait(20)
            self.assertTrue(condition(), text_box.translation.text())

        with (mock.patch.object(bench_translate, "Server", lambda _, *rest: real(FAKE, *rest)),
              mock.patch.object(download, "has_model", lambda *_: True),
              mock.patch.object(download, "find_server", lambda _: Path("x")),
              mock.patch.object(gui, "screen_api", game),
              mock.patch.object(session, "screen_api", game),
              mock.patch.object(session, "load_recognizer", lambda: recognize)):
            window = gui.Window(settings)
            window.show()
            text_box, overlay = window.stage.text_box, window.overlay
            self.assertEqual(window.games.currentText(), "遊戲")
            window.primary.click()  # 模型還沒啟動，會先啟動再開始
            self.assertEqual(window.primary.text(), "停止翻譯")
            wait(lambda: overlay.subtitle.text == "譯:おはよう。")
            self.assertTrue(overlay.subtitle.isVisible())
            self.assertEqual(text_box.translation.text(), "譯:おはよう。")

            game.change(scene("どうする？", "帰る", "残る"))
            wait(lambda: [label.text for label in overlay.choices] == ["譯:帰る", "譯:残る"])
            self.assertTrue(all(label.isVisible() for label in overlay.choices))
            self.assertEqual(overlay.subtitle.text, "譯:どうする？")
            first, second = (label.geometry() for label in overlay.choices)
            self.assertEqual(first.left(), second.left())
            self.assertFalse(first.intersects(second))

            game.change(scene("また明日。"))
            wait(lambda: overlay.subtitle.text == "譯:また明日。")
            wait(lambda: not any(label.isVisible() for label in overlay.choices))
            self.assertTrue(game.capturable)
            self.assertEqual(len(overlay.captured()), 1 + len(overlay.choices))
            window.set_shared(False)
            self.assertFalse(game.capturable)
            self.assertIsNone(overlay.subtitle.captured)
            game.active = False
            wait(lambda: not overlay.subtitle.isVisible())
            game.active = True
            wait(lambda: overlay.subtitle.isVisible())

            window.select("1.8b-q4")  # 翻譯中換模型，會自動接手
            wait(lambda: window.running == "1.8b-q4")
            self.assertIsNotNone(window.live)
            game.change(scene("新しいモデル。"))
            wait(lambda: overlay.subtitle.text == "譯:新しいモデル。")

            window.stage.selected.emit((0.5, 0.5, 1.0, 0.75))
            wait(lambda: (181, 640, 3) in game.shapes)

            game.open = False
            wait(lambda: window.live is None)
            self.assertFalse(overlay.subtitle.isVisible())
            self.assertIn("關閉", text_box.translation.text())

            window.source.setText("先輩、おはよう")
            window.source.returnPressed.emit()
            wait(lambda: text_box.translation.text() == "譯:先輩、おはよう")
            process = window.engine.server.process
            window.close()
            self.assertIsNotNone(process.poll())

    def test_captured_overlay_is_erased(self):
        pixels = np.full((200, 300, 3), 255, np.uint8)
        session._erase(pixels, (100, 100, 300, 200), [(90, 190, 50, 30), (0, 0, 20, 20)])
        self.assertEqual(int((pixels == 0).sum()), 40 * 30 * 3)
        self.assertEqual(pixels[90, 0, 0], 0)

    def test_overlay_position(self):
        from PySide6.QtCore import QRect, QSize
        from galgame_translate import overlay_window

        # 第二個螢幕放大 150%
        screens = [(QRect(0, 0, 1920, 1080), 1.0), (QRect(1920, 0, 1707, 960), 1.5)]
        self.assertEqual(
            overlay_window.to_logical(QRect(2220, 300, 1500, 900), screens),
            QRect(2120, 200, 1000, 600))
        game = QRect(0, 0, 1280, 720)
        above = overlay_window.place(game, QRect(100, 500, 600, 60), QSize(400, 80))
        self.assertEqual((above.x(), above.y()), (100, 410))
        below = overlay_window.place(game, QRect(100, 10, 600, 60), QSize(400, 80))
        self.assertEqual((below.x(), below.y()), (100, 79))
        boxes = [QRect(500, 100, 200, 30), QRect(520, 180, 160, 30)]
        self.assertEqual(overlay_window.choice_column(game, boxes, 300), 729)
        wide = [QRect(340, 100, 700, 30), QRect(340, 180, 700, 30)]
        self.assertEqual(overlay_window.choice_column(game, wide, 300), 10)

    def test_split_speaker(self):
        from galgame_translate.overlay_window import split_speaker

        self.assertEqual(split_speaker("美咲：「你好」"), ("美咲", "「你好」"))
        self.assertEqual(split_speaker("美咲「你好」"), ("美咲", "「你好」"))
        self.assertEqual(split_speaker("她說：「你好」"), ("她說", "「你好」"))
        self.assertEqual(split_speaker("夕陽很刺眼。"), ("", "夕陽很刺眼。"))


class FakeGame:
    """代替 Windows 擷取介面的假遊戲。"""

    def __init__(self):
        self.scene, self.shade = scene("おはよう。"), 10
        self.open = self.active = True
        self.shapes = []

    def change(self, new):
        self.scene, self.shade = new, (self.shade + 60) % 250

    def windows(self):
        return [mock.Mock(id=7, title="遊戲")]

    def exists(self, _):
        return self.open

    def is_active(self, _):
        return self.active

    def rect(self, _):
        return 0, 0, 1280, 720

    def capture(self, _):
        return np.full((720, 1280, 3), self.shade, np.uint8)

    def is_visible(self, _):
        return True

    def set_capturable(self, _, capturable):
        self.capturable = capturable
        return True


if __name__ == "__main__":
    unittest.main()
