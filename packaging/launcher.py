"""PyInstaller 進入點。沒有帶指令時開啟圖形介面。"""

import os
import sys

# 圖形版沒有主控台，補上輸出位置，避免套件印訊息時出錯
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from galgame_translate.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or ["gui"]))
