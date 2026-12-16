"""用同一批遊戲截圖比較多個 OCR 引擎的準確度與速度。

截圖旁若有同名 .txt（UTF-8，內容為正確原文），就會計算字元錯誤率。
資料夾裡若有 crops.json（{"檔名": "左,上,寬,高"}），該圖會改用自己的字幕區。
"""

import csv
import json
import statistics
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _meiki() -> Callable:
    from meikiocr import MeikiOCR

    ocr = MeikiOCR()
    return lambda image: "".join(line["text"] for line in ocr.run_ocr(image))


def _paddle() -> Callable:
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv6_small_det",
        text_recognition_model_name="PP-OCRv6_small_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        engine="onnxruntime",
    )
    return lambda image: "".join(t for page in ocr.predict(image) for t in page["rec_texts"])


def _manga() -> Callable:
    from manga_ocr import MangaOcr
    from PIL import Image

    ocr = MangaOcr()
    return lambda image: ocr(Image.fromarray(image[:, :, ::-1]))


ENGINES = {"meiki": _meiki, "paddle": _paddle, "manga": _manga}


def normalize(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def char_error_rate(expected: str, actual: str) -> float:
    expected, actual = normalize(expected), normalize(actual)
    if not expected:
        return 0.0 if not actual else 1.0
    row = list(range(len(actual) + 1))
    for i, a in enumerate(expected, 1):
        previous, row[0] = row[0], i
        for j, b in enumerate(actual, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (a != b))
    return row[-1] / len(expected)


def parse_crop(value: str) -> tuple[float, float, float, float]:
    """解析 "左,上,寬,高"，每個值都是畫面比例 0 到 1。"""
    parts = tuple(float(p) for p in value.split(","))
    if len(parts) != 4:
        raise ValueError("裁切範圍需要四個數字：左,上,寬,高")
    x, y, w, h = parts
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1 or y + h > 1:
        raise ValueError("裁切範圍必須落在 0 到 1 之間")
    return x, y, w, h


def crop_image(image, crop: tuple[float, float, float, float]):
    height, width = image.shape[:2]
    x, y, w, h = crop
    return image[int(y * height) : int((y + h) * height), int(x * width) : int((x + w) * width)]


def load_crops(folder: Path) -> dict[str, tuple[float, float, float, float]]:
    path = folder / "crops.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return {name: parse_crop(value) for name, value in data.items()}


def load_image(path: Path):
    import cv2
    import numpy as np

    # cv2.imread 在 Windows 讀不到含中日文的路徑
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"無法讀取圖片：{path}")
    return image


def run(folder: Path, engines: list[str], crop, output: Path) -> list[dict]:
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"{folder} 裡沒有圖片")
    crops = load_crops(folder)
    images = {p: crop_image(load_image(p), crops.get(p.name, crop)) for p in paths}
    rows = []
    for name in engines:
        try:
            recognize = ENGINES[name]()
        except ImportError as error:
            print(f"略過 {name}：缺少套件（{error.name}）")
            continue
        recognize(images[paths[0]])  # 暖機，不計時
        for path in paths:
            start = time.perf_counter()
            text = recognize(images[path])
            elapsed = time.perf_counter() - start
            truth = path.with_suffix(".txt")
            rate = None
            if truth.exists():
                rate = char_error_rate(truth.read_text(encoding="utf-8-sig"), text)
            rows.append(
                {"engine": name, "image": path.name, "seconds": elapsed, "cer": rate, "text": text}
            )
    if rows:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return rows


def summarize(rows: list[dict]) -> list[str]:
    lines = []
    for name in dict.fromkeys(r["engine"] for r in rows):
        mine = [r for r in rows if r["engine"] == name]
        rates = [r["cer"] for r in mine if r["cer"] is not None]
        accuracy = f"平均字元錯誤率 {statistics.mean(rates):.1%}" if rates else "沒有正確答案可比對"
        seconds = statistics.median(r["seconds"] for r in mine)
        lines.append(f"{name}: {len(mine)} 張，中位數 {seconds:.2f} 秒，{accuracy}")
    return lines
