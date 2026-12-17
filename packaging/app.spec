# 同一個資料夾放兩個執行檔：圖形版沒有主控台視窗，指令版供測試使用
from PyInstaller.utils.hooks import collect_all

datas, binaries, hiddenimports = collect_all("meikiocr")
datas += [("../build-fonts/*", "fonts")]
a = Analysis(["launcher.py"], datas=datas, binaries=binaries, hiddenimports=hiddenimports)
pyz = PYZ(a.pure)
programs = [
    EXE(pyz, a.scripts, exclude_binaries=True, name=name, console=console,
        icon="../app.ico")
    for name, console in (("GalGame翻譯器", False), ("galgame-translate", True))
]
COLLECT(*programs, a.binaries, a.datas, name="galgame-translate")
