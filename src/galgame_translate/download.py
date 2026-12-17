"""下載翻譯模型與 llama.cpp：可以續傳，並核對 SHA-256。"""

import hashlib
import os
import shutil
import tempfile
import threading
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

from .models import Model

CHUNK = 1024 * 1024
LLAMA_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13361/"
    "llama-b13361-bin-win-vulkan-x64.zip"
)
LLAMA_SIZE = 30597316
LLAMA_SHA256 = "987b5fc2058fdbefac6cd17eeafb3cc64304ecb3a9a829ea9f1f3b88ed7467e4"


class Cancelled(Exception):
    pass


def fetch(
    url: str, target: Path, size: int, sha256: str,
    progress: Callable[[int], None], cancel: threading.Event,
) -> None:
    """下載到 .part 檔，核對無誤才改成正式檔名。取消後再次下載會接續。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    done = 0
    if part.exists() and part.stat().st_size <= size:
        with part.open("rb") as file:
            while block := file.read(CHUNK):
                if cancel.is_set():
                    raise Cancelled
                digest.update(block)
                done += len(block)
    if shutil.disk_usage(target.parent).free < size - done:
        raise RuntimeError(f"磁碟空間不足，還需要 {(size - done) / 1e9:.1f} GB")
    if done < size:
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        with urllib.request.urlopen(request, timeout=30) as response:
            if done and response.status != 206:  # 伺服器不支援續傳，從頭開始
                digest, done = hashlib.sha256(), 0
            with part.open("ab" if done else "wb") as file:
                while block := response.read(CHUNK):
                    if cancel.is_set():
                        raise Cancelled
                    file.write(block)
                    digest.update(block)
                    done += len(block)
                    progress(done)
    if done < size:
        raise RuntimeError("下載中斷，請再按一次下載，會從中斷處繼續")
    if digest.hexdigest() != sha256:
        part.unlink()
        raise RuntimeError("下載的檔案內容不正確，已刪除，請重新下載")
    os.replace(part, target)


def model_path(folder: Path, model: Model) -> Path:
    return folder / "models" / model.filename


def has_model(folder: Path, model: Model) -> bool:
    path = model_path(folder, model)
    return path.is_file() and path.stat().st_size == model.size


def find_server(folder: Path) -> Path | None:
    """優先使用資料夾裡的 llama-server，其次是系統已安裝的。"""
    for name in ("llama-server.exe", "llama-server"):
        if (folder / "llama" / name).is_file():
            return folder / "llama" / name
    found = shutil.which("llama-server")
    return Path(found) if found else None


def install_server(folder: Path, progress: Callable[[int], None], cancel: threading.Event) -> None:
    if os.name != "nt":
        raise RuntimeError("找不到 llama-server，請先安裝 llama.cpp")
    archive = folder / "llama.zip"
    fetch(LLAMA_URL, archive, LLAMA_SIZE, LLAMA_SHA256, progress, cancel)
    # 先完整解壓縮再搬過去，避免中斷後留下缺檔的資料夾
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        with zipfile.ZipFile(archive) as file:
            file.extractall(temp)
        shutil.copytree(temp, folder / "llama", dirs_exist_ok=True)
    archive.unlink()
