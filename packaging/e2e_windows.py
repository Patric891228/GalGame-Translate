"""在 Windows 上實際操作打包後的程式：下載模型，並即時翻譯另一個視窗裡的假遊戲。"""

import os
import subprocess
import sys
import time
from pathlib import Path

from PIL import ImageGrab
from pywinauto import Desktop, mouse
from pywinauto.keyboard import send_keys

folder, output = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
output.mkdir(parents=True, exist_ok=True)
game_process = subprocess.Popen([sys.executable, str(Path(__file__).with_name("fake_game.py"))])
game = Desktop(backend="uia").window(title="テストゲーム")
game.wait("visible", 60)
process = subprocess.Popen(
    [str(folder / "GalGame翻譯器.exe")], cwd=folder,
    env={**os.environ, "GALGAME_TRANSLATE_CAPTURABLE": "1" if "--show" in sys.argv else ""})
window = Desktop(backend="uia").window(title="GalGame 翻譯器", control_type="Window")


def shot(name):
    ImageGrab.grab().save(output / f"{name}.png")


def control(title, kind="Button"):
    return window.child_window(title=title, control_type=kind)


def editor(index):
    """0 是日文原文，1 是中文譯文，依左右位置排列。"""
    found = [c for c in window.descendants() if c.element_info.class_name == "QPlainTextEdit"]
    return sorted(found, key=lambda c: c.rectangle().left)[index]


def read(index):
    return editor(index).iface_text.DocumentRange.GetText(-1).strip()


def wait(condition, seconds, what):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        assert process.poll() is None, "程式意外結束"
        try:
            if condition():
                print("OK", what, flush=True)
                return
        except Exception:
            pass
        time.sleep(0.5)
    shot("failed")
    raise SystemExit(f"逾時：{what}")


try:
    wait(lambda: window.exists(), 90, "開啟視窗")
    window.set_focus()
    # 選最小的模型，節省測試時間
    combo = control("翻譯模型", "ComboBox")
    combo.set_focus()
    send_keys("{HOME}")
    time.sleep(1)
    print("自動選到的視窗：", control("遊戲視窗", "ComboBox").window_text(),
          control("遊戲視窗", "ComboBox").wrapper_object().selected_text(), flush=True)
    shot("1-start")
    control("開始即時翻譯").click_input()  # 會自動下載、啟動模型，再開始翻譯
    time.sleep(3)
    shot("2-download")
    wait(lambda: control("停止").exists(), 600, "下載並啟動模型")
    time.sleep(1)

    def play(expected, name):
        wait(lambda: expected in read(0) and read(1), 180, f"自動翻譯：{expected}")
        print(read(0), "=>", read(1), flush=True)
        time.sleep(0.5)
        overlay = Desktop(backend="win32").window(title="GalGame 譯文")
        assert overlay.is_visible(), "沒有顯示譯文視窗"
        print("譯文視窗", overlay.rectangle(), "遊戲", game.rectangle(), flush=True)
        shot(name)

    game.set_focus()
    play("駅前で待ってるね", "3-live")
    game.click_input(coords=(300, 200))
    play("教室を出ていった", "4-next")
    game.click_input(coords=(300, 200))
    play("一緒に帰ろうか？", "5-next")
    time.sleep(4)
    assert "一緒に帰ろうか" in read(0), "字幕沒變，卻換成別的內容"

    window.set_focus()
    time.sleep(1)
    assert not Desktop(backend="win32").window(
        title="GalGame 譯文", visible_only=False).is_visible(), "離開遊戲後譯文沒有隱藏"
    shot("6-back")
    control("停止即時翻譯").click_input()
    wait(lambda: control("開始即時翻譯").exists(), 10, "停止即時翻譯")
    editor(0).click_input()
    send_keys("^a先輩、今日も一緒に帰りませんか？")
    control("翻譯").click_input()
    wait(lambda: "先輩" in read(0) and read(1)
         and window.child_window(title_re="翻譯完成.*", control_type="Text").exists(), 60, "手動翻譯")
    print(read(0), "=>", read(1), flush=True)

    window.close()
    process.wait(30)
    time.sleep(1)
    left = subprocess.run(["tasklist"], capture_output=True, text=True, errors="replace").stdout
    assert "llama-server" not in left, "關閉後 llama-server 還在執行"
    print("OK 關閉後沒有殘留程式")
except Exception:
    shot("failed")
    raise
finally:
    game_process.kill()
    if process.poll() is None:
        process.kill()
