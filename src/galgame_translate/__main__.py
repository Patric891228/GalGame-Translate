import argparse
import json
import sys
from pathlib import Path

from . import bench_ocr, bench_translate, hardware
from .models import TIERS, recommend

PLACEMENT = {"gpu": "全部放 GPU", "partial": "部分層放 CPU", "cpu": "CPU 執行"}


def show_hardware() -> None:
    hw = hardware.detect()
    print(f"系統：{hw.system}")
    print(f"CPU：{hw.cpu_cores} 核心")
    print(f"RAM：{hw.ram_total_gb:.1f} GB，可用 {hw.ram_free_gb:.1f} GB")
    for gpu in hw.gpus:
        print(
            f"GPU：{gpu.name}，VRAM {gpu.vram_total_gb:.1f} GB，"
            f"可用 {gpu.vram_free_gb:.1f} GB，驅動 {gpu.driver}"
        )
    if not hw.gpus:
        print("GPU：沒有偵測到支援的獨立顯示卡")
    free = hw.best_gpu.vram_free_gb if hw.best_gpu else 0.0
    print("\n推薦的翻譯模型（請在遊戲執行中偵測，結果才準確）：")
    for tier, label in TIERS.items():
        choice = recommend(free, tier)
        print(f"  {label}：{choice.model.filename}，{PLACEMENT[choice.placement]}")
        print(f"    {choice.model.url}")


def show_windows() -> None:
    from .x11 import X11

    with X11() as x11:
        windows = x11.windows()
    for w in windows:
        print(f"{w.id:#x}  {w.width}x{w.height}  {w.title}")
    if not windows:
        print("沒有可擷取的視窗")


def live(args: argparse.Namespace) -> None:
    from . import overlay
    from .live import TextWatcher, Translator
    from .x11 import X11, find_window

    if args.model and not args.model.is_file():
        raise ValueError(f"找不到模型檔：{args.model}")
    crop = bench_ocr.parse_crop(args.crop)
    with X11() as x11:
        window = find_window(x11.windows(), args.window)
    print(f"遊戲視窗：{window.title}")
    glossary = {}
    if args.glossary:
        glossary = json.loads(args.glossary.read_text(encoding="utf-8-sig"))
    try:
        watcher = TextWatcher(bench_ocr.ENGINES[args.engine]())
    except ImportError as error:
        raise RuntimeError(f"缺少 OCR 套件：{error.name}") from error

    def start(translate) -> None:
        def work(image) -> str | None:
            text = watcher.feed(image)
            if not text:
                return text
            result = translate(text)
            print(f"{text}\n  → {result}", flush=True)
            return result

        print("開始翻譯，按 Ctrl+C 結束", flush=True)
        overlay.run(window.id, crop, args.interval, work)

    if not args.model:
        print("沒有指定 --model，只顯示辨識到的日文")
        start(lambda text: text)
        return
    convert = bench_translate.converter(args.model)
    with bench_translate.Server([args.server], args.model, args.gpu_layers) as server:
        start(Translator(lambda text, history: convert(server.chat(
            bench_translate.build_request(args.model, text, history, glossary)
        ))))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="galgame_translate")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hardware", help="偵測硬體並推薦模型")

    ocr = commands.add_parser("bench-ocr", help="比較 OCR 引擎")
    ocr.add_argument("folder", type=Path, help="截圖資料夾")
    ocr.add_argument("--engines", nargs="+", choices=bench_ocr.ENGINES, default=["meiki"])
    ocr.add_argument("--crop", default="0,0,1,1", help="字幕區：左,上,寬,高（畫面比例 0 到 1）")
    ocr.add_argument("--output", type=Path, default=Path("results/ocr.csv"))

    mt = commands.add_parser("bench-translate", help="比較翻譯模型")
    mt.add_argument("models", nargs="+", type=Path, help="GGUF 模型檔")
    mt.add_argument("--server", default="llama-server", help="llama-server 執行檔路徑")
    mt.add_argument("--samples", type=Path, default=Path("samples/dialogue.json"))
    mt.add_argument("--gpu-layers", type=int, default=99, help="放到 GPU 的層數，0 為純 CPU")
    mt.add_argument("--output", type=Path, default=Path("results/translate.csv"))

    if sys.platform == "linux":
        commands.add_parser("windows", help="列出可以擷取的視窗")
        play = commands.add_parser("live", help="即時翻譯遊戲視窗")
        play.add_argument("window", help="視窗標題的一部分，或 windows 指令列出的編號")
        play.add_argument("--crop", default="0,0.7,1,0.3", help="字幕區：左,上,寬,高（0 到 1）")
        play.add_argument("--model", type=Path, help="GGUF 模型檔；省略時只顯示辨識結果")
        play.add_argument("--server", default="llama-server", help="llama-server 執行檔路徑")
        play.add_argument("--gpu-layers", type=int, default=99, help="放到 GPU 的層數，0 為純 CPU")
        play.add_argument("--glossary", type=Path, help='人名對照 JSON，例如 {"美咲": "美咲"}')
        play.add_argument("--engine", choices=bench_ocr.ENGINES, default="meiki")
        play.add_argument("--interval", type=float, default=0.25, help="擷取間隔秒數")

    args = parser.parse_args(argv)
    if args.command == "hardware":
        show_hardware()
        return 0
    try:
        if args.command == "windows":
            show_windows()
            return 0
        if args.command == "live":
            live(args)
            return 0
        if args.command == "bench-ocr":
            crop = bench_ocr.parse_crop(args.crop)
            rows = bench_ocr.run(args.folder, args.engines, crop, args.output)
            lines = bench_ocr.summarize(rows)
        else:
            for model in args.models:
                if not model.is_file():
                    raise ValueError(f"找不到模型檔：{model}")
            rows = bench_translate.run(
                [args.server], args.models, args.samples, args.gpu_layers, args.output
            )
            lines = bench_translate.summarize(rows)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"錯誤：{error}", file=sys.stderr)
        return 1
    if not rows:
        print("沒有產生任何結果", file=sys.stderr)
        return 1
    print("\n".join(lines))
    print(f"完整結果：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
