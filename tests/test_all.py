import csv
import sys
import tempfile
import unittest
from pathlib import Path

from galgame_translate import bench_ocr, bench_translate, hardware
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


if __name__ == "__main__":
    unittest.main()
