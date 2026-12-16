# GalGame Translate

為未漢化的日文 GalGame 提供即時字幕翻譯（日文 → 繁體中文），全程在本機執行。

> 目前在第一步：實測 OCR 與翻譯模型。即時翻譯與覆蓋視窗尚未開始。第一版目標平台為 Windows 11。

## 專案目標

1. **OCR 模組**：擷取遊戲畫面中的字幕區域，辨識日文文字。需處理直排與橫排、特殊字型，以及文字逐字浮現的情況。
2. **翻譯模組**：以地端模型將日文翻成繁體中文，並保持對話上下文與角色名稱一致。
3. **硬體偵測與模型選擇**：偵測使用者的 CPU、GPU（含 VRAM）與 RAM，自動推薦適合的 OCR 與翻譯模型。
4. **負載調整**：讓使用者選擇負載程度（例如輕量、平衡、高品質），在速度、資源占用與翻譯品質之間取捨。
5. **嵌字顯示**：不修改遊戲原字幕，以透明覆蓋視窗將繁體中文譯文顯示在原文旁邊。

## 模型實測工具

需要 Python 3.10 以上。在專案資料夾執行：

```
python -m pip install -e .
python -m galgame_translate hardware
```

`hardware` 會列出 CPU、RAM、NVIDIA 顯示卡與可用 VRAM，並推薦翻譯模型。請在遊戲執行中偵測。

### 比較翻譯模型

1. 從 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) 下載 `win-vulkan-x64` 版並解壓縮。
2. 用 `hardware` 列出的網址下載模型，放進 `models` 資料夾。
3. 執行比較，可以一次列出多個模型：

```
python -m galgame_translate bench-translate models/Hy-MT2-1.8B-Q8_0.gguf --server C:/llama/llama-server.exe
```

VRAM 放不下整個模型時，用 `--gpu-layers` 減少放到 GPU 的層數。

### 比較 OCR

```
python -m pip install -e ".[meiki]"
python -m galgame_translate bench-ocr screenshots --crop 0,0.7,1,0.3
```

- `--crop` 是字幕區的左、上、寬、高，以畫面比例表示。
- 不同遊戲的字幕區不同時，在資料夾放 `crops.json`，例如 `{"a.png": "0,0.7,1,0.3"}`。
- 截圖旁放同名的 `.txt`（正確原文），就會計算字元錯誤率。
- 其他引擎：安裝 `paddle` 或 `manga` 選項後，加上 `--engines meiki paddle manga`。

結果存在 `results` 資料夾。`models`、`results` 與 `screenshots` 都不會進版控，請勿將遊戲截圖上傳到這個公開 repo。

### 執行測試

```
python -m unittest discover -s tests
```
