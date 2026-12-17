"""產生執行檔圖示。"""

import sys
from pathlib import Path

from PySide6.QtGui import QFontDatabase, QGuiApplication

from galgame_translate import theme

app = QGuiApplication(sys.argv[:1])
QFontDatabase.addApplicationFont(str(Path("build-fonts/Huninn-Regular.ttf")))
if not theme.icon().pixmap(256, 256).save(sys.argv[1], "ICO"):
    raise SystemExit("無法產生圖示")
