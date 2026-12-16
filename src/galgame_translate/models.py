"""翻譯模型清單，以及依可用 VRAM 與負載等級推薦模型。"""

from dataclasses import dataclass

TIERS = {"light": "輕量", "balanced": "平衡", "quality": "高品質"}


@dataclass(frozen=True)
class Model:
    key: str
    repo: str
    filename: str
    size_gb: float

    @property
    def vram_needed_gb(self) -> float:
        """估算值，待實測後調整。"""
        return self.size_gb * 1.2 + 1

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/main/{self.filename}"


_SMALL = "tencent/Hy-MT2-1.8B-GGUF"
_LARGE = "tencent/Hy-MT2-7B-GGUF"
MODELS = {
    m.key: m
    for m in (
        Model("1.8b-q4", _SMALL, "Hy-MT2-1.8B-Q4_K_M.gguf", 1.13),
        Model("1.8b-q6", _SMALL, "Hy-MT2-1.8B-Q6_K.gguf", 1.47),
        Model("1.8b-q8", _SMALL, "Hy-MT2-1.8B-Q8_0.gguf", 1.91),
        Model("7b-q4", _LARGE, "Hy-MT2-7B-Q4_K_M.gguf", 4.62),
        Model("7b-q6", _LARGE, "HY-MT2-7B-Q6_K.gguf", 6.16),
        Model("7b-q8", _LARGE, "HY-MT2-7B-Q8_0.gguf", 7.98),
    )
}

# (可用 VRAM 下限 GB, {負載等級: 模型})，由大到小排列
_TABLE = (
    (11.0, {"light": "7b-q4", "balanced": "7b-q6", "quality": "7b-q8"}),
    (7.0, {"light": "1.8b-q8", "balanced": "7b-q4", "quality": "7b-q6"}),
    (4.0, {"light": "1.8b-q4", "balanced": "1.8b-q8", "quality": "7b-q4"}),
    (0.0, {"light": "1.8b-q4", "balanced": "1.8b-q6", "quality": "1.8b-q8"}),
)


@dataclass(frozen=True)
class Recommendation:
    model: Model
    placement: str  # "gpu"、"partial"（部分層放 CPU）或 "cpu"


def recommend(free_vram_gb: float, tier: str) -> Recommendation:
    if tier not in TIERS:
        raise ValueError(f"未知的負載等級：{tier}")
    model = next(MODELS[row[tier]] for floor, row in _TABLE if free_vram_gb >= floor)
    if free_vram_gb >= model.vram_needed_gb:
        return Recommendation(model, "gpu")
    if free_vram_gb >= MODELS["1.8b-q4"].vram_needed_gb:
        return Recommendation(model, "partial")
    return Recommendation(model, "cpu")
