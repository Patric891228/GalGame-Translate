"""用同一批句子比較多個 GGUF 翻譯模型，透過 llama.cpp 的 llama-server 執行。"""

import csv
import json
import socket
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from .hardware import NO_WINDOW

CONTEXT_LINES = 3

SAKURA_SYSTEM = (
    "你是一个视觉小说翻译模型，可以通顺地使用给定的术语表以指定的风格将日文翻译成简体中文，"
    "并联系上下文正确使用人称代词，注意不要混淆使役态和被动态的主语和宾语，"
    "不要擅自添加原文中没有的特殊符号，也不要擅自增加或减少换行。"
)


def is_sakura(model: Path) -> bool:
    name = model.name.lower()
    return "sakura" in name or "galtransl" in name


def build_request(model: Path, text: str, history: list[tuple[str, str]], glossary: dict) -> dict:
    """history 為 (原文, 譯文) 清單，由舊到新。"""
    # 只附這句出現的詞，否則小模型會把無關的人名套進譯文
    glossary = {src: dst for src, dst in glossary.items() if src in text}
    if is_sakura(model):
        parts = []
        if history:
            parts.append("历史翻译：" + "\n".join(target for _, target in history))
        terms = "\n".join(f"{src}->{dst}" for src, dst in glossary.items())
        parts.append(f"参考以下术语表（可为空，格式为src->dst #备注）：\n{terms}")
        parts.append(
            "根据以上术语表的对应关系和备注，结合历史剧情和上下文，"
            f"将下面的文本从日文翻译成简体中文：\n{text}"
        )
        return {
            "messages": [
                {"role": "system", "content": SAKURA_SYSTEM},
                {"role": "user", "content": "\n\n".join(parts)},
            ],
            "temperature": 0.3,
            "top_p": 0.8,
            "max_tokens": 512,
        }
    parts = []
    if history:
        parts.append("【背景信息】\n" + "\n".join(source for source, _ in history))
    if glossary:
        terms = "\n".join(f"{src} 翻译成 {dst}" for src, dst in glossary.items())
        parts.append(f"参考下面的翻译：\n{terms}")
    parts.append(
        "将以下文本翻译为繁体中文，注意只需要输出翻译后的结果，不要额外解释：\n\n" + text
    )
    return {
        "messages": [{"role": "user", "content": "\n\n".join(parts)}],
        "temperature": 0.7,
        "top_p": 0.6,
        "top_k": 20,
        "repeat_penalty": 1.05,
        "max_tokens": 512,
    }


def warm_up(server, model: Path) -> float:
    """先送出長短不一的內容，讓 GPU 的一次性準備在啟動時完成。回傳花費秒數。"""
    line = "美咲「ねえ、明日の放課後、みんなで一緒に駅前の喫茶店に行ってみない？」"
    start = time.perf_counter()
    for count in (0, 1, CONTEXT_LINES, CONTEXT_LINES * 2, CONTEXT_LINES * 4):
        server.chat(build_request(model, line, [(line, line)] * count, {"美咲": "美咲"}))
    server.chat(build_request(model, "うん。", [], {}))
    return time.perf_counter() - start


def load_samples(path: Path) -> tuple[dict, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data.get("glossary", {}), data["lines"]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Server:
    def __init__(self, command: list[str], model: Path, gpu_layers: int | str, timeout: float = 180):
        self.url = f"http://127.0.0.1:{(port := _free_port())}"
        self.log = tempfile.TemporaryFile()
        self.process = subprocess.Popen(
            [*command, "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
             "-ngl", str(gpu_layers), "-c", "4096", "-np", "1"],
            stdin=subprocess.DEVNULL,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            creationflags=NO_WINDOW,
        )
        self.timeout = timeout
        self.timings: dict = {}  # 最近一次請求的耗時，由 llama-server 回報

    def __enter__(self):
        try:
            self._wait()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.log.close()

    def _wait(self):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server 啟動失敗：\n{self._tail()}")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2):
                    return
            except (urllib.error.URLError, OSError):
                time.sleep(0.3)
        raise RuntimeError(f"llama-server 逾時未就緒：\n{self._tail()}")

    def _tail(self) -> str:
        self.log.seek(0)
        return self.log.read().decode("utf-8", "replace")[-1500:]

    def chat(self, payload: dict) -> str:
        request = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.load(response)
        self.timings = result.get("timings", {})
        return result["choices"][0]["message"]["content"].strip()


def _to_traditional():
    try:
        from opencc import OpenCC
    except ImportError:
        print("未安裝 opencc，Sakura 系列的譯文會維持簡體")
        return lambda text: text
    return OpenCC("s2twp").convert


def run(command: list[str], models: list[Path], samples: Path, gpu_layers: int, output: Path):
    glossary, lines = load_samples(samples)
    rows = []
    for model in models:
        convert = _to_traditional() if is_sakura(model) else lambda text: text
        history: list[tuple[str, str]] = []
        with Server(command, model, gpu_layers) as server:
            print(f"{model.name}: 暖機 {warm_up(server, model):.1f} 秒", flush=True)
            for line in lines:
                payload = build_request(model, line, history[-CONTEXT_LINES:], glossary)
                start = time.perf_counter()
                result = server.chat(payload)
                elapsed = time.perf_counter() - start
                history.append((line, result))
                rows.append(
                    {"model": model.name, "seconds": elapsed,
                     "prompt_tokens": server.timings.get("prompt_n"),
                     "prompt_ms": server.timings.get("prompt_ms"),
                     "output_tokens": server.timings.get("predicted_n"),
                     "output_ms": server.timings.get("predicted_ms"),
                     "source": line, "translation": convert(result)}
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(rows: list[dict]) -> list[str]:
    lines = []
    for name in dict.fromkeys(r["model"] for r in rows):
        seconds = [r["seconds"] for r in rows if r["model"] == name]
        lines.append(
            f"{name}: {len(seconds)} 句，中位數 {statistics.median(seconds):.2f} 秒，"
            f"最慢 {max(seconds):.2f} 秒"
        )
    return lines
