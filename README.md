# GalGame Translate

為未漢化的日文 GalGame 提供即時字幕翻譯（日文 → 繁體中文），全程在本機執行。

> 模型實測工具可在 Windows 與 Linux 使用。即時翻譯與覆蓋視窗目前只有 Linux 的指令列早期版本，Windows 11 版尚未開始。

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

`hardware` 會列出 CPU、RAM、顯示卡與可用 VRAM（支援 NVIDIA，Linux 另支援 AMD），並推薦翻譯模型。請在遊戲執行中偵測。

### 比較翻譯模型

1. 從 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) 下載 `win-vulkan-x64` 版（Linux 為 `ubuntu-vulkan-x64`）並解壓縮。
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

## Linux 即時翻譯（早期版本）

```
python -m pip install -e ".[live]"
python -m galgame_translate windows
python -m galgame_translate live "遊戲標題" --crop 0,0.7,1,0.3 --model models/Hy-MT2-1.8B-Q8_0.gguf --server llama/llama-server
```

- `windows` 列出可以擷取的視窗，`live` 用標題的一部分或編號指定遊戲。
- 省略 `--model` 時只顯示辨識到的日文，可以先用來確認 `--crop` 框對位置。
- `--glossary names.json` 可以固定人名譯法，內容如 `{"美咲": "美咲"}`。
- 譯文視窗不會擋住滑鼠點擊，切到其他程式時會自動隱藏。遊戲關閉時程式會一起結束。

適用於 X11 桌面，以及 Wayland 桌面上經由 XWayland 執行的 Wine / Proton 遊戲。以原生 Wayland 執行的遊戲不會出現在清單中，請關閉 Proton 的 Wayland 選項（例如移除 `PROTON_ENABLE_WAYLAND=1`）。

## 執行測試

```
python -m unittest discover -s tests
```
