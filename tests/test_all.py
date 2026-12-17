import csv
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

from galgame_translate import bench_ocr, bench_translate, hardware
from galgame_translate.live import TextWatcher, Translator
from galgame_translate.models import MODELS, recommend
from galgame_translate.overlay import place
from galgame_translate.x11 import Window, find_window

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

    def test_read_amd_gpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            for card, used in (("card0", "1000000000"), ("card1", "broken")):
                device = Path(tmp) / card / "device"
                device.mkdir(parents=True)
                (device / "mem_info_vram_total").write_text("16000000000\n")
                (device / "mem_info_vram_used").write_text(used)
            gpus = hardware.read_amd_gpus(Path(tmp))
        self.assertEqual([(g.vram_total_gb, g.vram_free_gb) for g in gpus], [(16, 15)])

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


class LiveTest(unittest.TestCase):
    def test_watcher_waits_for_complete_text(self):
        texts = ["お", "おは", "おはよう", "おはよう", "おはよう", "", "", "次", "次"]
        frames = iter(texts)
        watcher = TextWatcher(lambda _: next(frames))
        seen = [watcher.feed(array("b", [i])) for i in range(len(texts))]
        self.assertEqual(
            seen, [None, None, None, "おはよう", None, None, "", None, "次"]
        )

    def test_watcher_skips_ocr_when_image_is_unchanged(self):
        calls = []
        watcher = TextWatcher(lambda _: calls.append(1) or "文")
        self.assertEqual([watcher.feed(array("b", [0])) for _ in range(3)], [None, "文", None])
        self.assertEqual(len(calls), 1)

    def test_translator_context_and_cache(self):
        calls = []

        def translate(text, history):
            calls.append((text, [source for source, _ in history]))
            return f"譯{text}"

        translator = Translator(translate)
        for text in ("一", "二", "二つ", "一"):
            self.assertEqual(translator(text), f"譯{text}")
        # 「二」是「二つ」的前半句，不當成前文；重複的「一」使用快取
        self.assertEqual(calls, [("一", []), ("二", ["一"]), ("二つ", ["一"])])


class WindowTest(unittest.TestCase):
    game = Window(0x10, "ゲーム Title", 100, 50, 1000, 600)

    def test_find_window(self):
        other = Window(0x20, "Other title", 0, 0, 10, 10)
        windows = [self.game, other]
        self.assertEqual(find_window(windows, "0x10"), self.game)
        self.assertEqual(find_window(windows, "ゲーム"), self.game)
        for query in ("title", "none"):
            with self.assertRaises(ValueError):
                find_window(windows, query)

    def test_place(self):
        self.assertEqual(place(self.game, (0.1, 0.7, 0.8, 0.3), (400, 80)), (200, 382))
        self.assertEqual(place(self.game, (0, 0, 1, 0.2), (400, 80)), (100, 178))


if __name__ == "__main__":
    unittest.main()
