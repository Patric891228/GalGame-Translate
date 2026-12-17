"""翻譯模型清單，以及依可用 VRAM 與負載等級推薦模型。"""

from dataclasses import dataclass

TIERS = {"light": "輕量", "balanced": "平衡", "quality": "高品質"}


@dataclass(frozen=True)
class Model:
    key: str
    repo: str
    filename: str
    size: int  # 位元組
    sha256: str

    @property
    def size_gb(self) -> float:
        return self.size / 1e9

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
        Model("1.8b-q4", _SMALL, "Hy-MT2-1.8B-Q4_K_M.gguf", 1133080448,
              "dc5f44fcf1fa496ee7ad725982c0c8c553a4de00259b53af84c4b89fb0c06699"),
        Model("1.8b-q6", _SMALL, "Hy-MT2-1.8B-Q6_K.gguf", 1474785120,
              "d98fe604dec1f28f58f80d7d560f7177e584d3b8e5835862687660e5ff97cb40"),
        Model("1.8b-q8", _SMALL, "Hy-MT2-1.8B-Q8_0.gguf", 1908528192,
              "5c3fe0b1408a5ceb0143184ef247b11b579c525f4b02b060e6c851bb76fef1a4"),
        Model("7b-q4", _LARGE, "Hy-MT2-7B-Q4_K_M.gguf", 4624648896,
              "9f96256500f3fc1ab4d64336b58f52a949a95ad7516b0c229476eef782f9f77b"),
        Model("7b-q6", _LARGE, "HY-MT2-7B-Q6_K.gguf", 6164482720,
              "88ef0aba59952a4cfe4be36cb5baf797dbb370bc60e9dcbd7297036021e52831"),
        Model("7b-q8", _LARGE, "HY-MT2-7B-Q8_0.gguf", 7981928896,
              "58b3ad55dd6f6fa08c695cddc34fb5f8f708a844f78ae10508071914b0ed67c0"),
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
