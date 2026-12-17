"""偵測 CPU、RAM，以及 NVIDIA 與 AMD（僅 Linux）顯示卡。"""

import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import psutil

MIB = 1024 * 1024
GB = 1e9  # 與模型檔大小一致，使用十進位 GB


@dataclass
class Gpu:
    name: str
    vram_total_gb: float
    vram_free_gb: float
    driver: str


@dataclass
class Hardware:
    system: str
    cpu_cores: int
    ram_total_gb: float
    ram_free_gb: float
    gpus: list[Gpu]

    @property
    def best_gpu(self) -> Gpu | None:
        return max(self.gpus, key=lambda g: g.vram_free_gb, default=None)


def parse_nvidia_smi(output: str) -> list[Gpu]:
    gpus = []
    for line in output.strip().splitlines():
        name, total, free, driver = (part.strip() for part in line.rsplit(",", 3))
        try:
            gpus.append(Gpu(name, int(total) * MIB / GB, int(free) * MIB / GB, driver))
        except ValueError:
            continue  # 部分裝置會回報 [N/A]
    return gpus


def read_amd_gpus(drm: Path = Path("/sys/class/drm")) -> list[Gpu]:
    """Linux 的 amdgpu 驅動會在 sysfs 提供顯示卡記憶體用量。"""
    gpus = []
    for total_file in sorted(drm.glob("card[0-9]*/device/mem_info_vram_total")):
        device = total_file.parent
        try:
            total = int(total_file.read_text())
            used = int((device / "mem_info_vram_used").read_text())
        except (OSError, ValueError):
            continue
        try:
            name = (device / "product_name").read_text().strip()
        except OSError:
            name = ""  # 多數消費級顯示卡沒有這個檔案
        gpus.append(Gpu(name or "AMD 顯示卡", total / GB, (total - used) / GB, "amdgpu"))
    return gpus


def detect_nvidia_gpus() -> list[Gpu]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        result = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_nvidia_smi(result.stdout)


def detect() -> Hardware:
    memory = psutil.virtual_memory()
    return Hardware(
        system=f"{platform.system()} {platform.release()}",
        cpu_cores=psutil.cpu_count(logical=False) or psutil.cpu_count() or 1,
        ram_total_gb=memory.total / GB,
        ram_free_gb=memory.available / GB,
        gpus=detect_nvidia_gpus() + read_amd_gpus(),
    )
