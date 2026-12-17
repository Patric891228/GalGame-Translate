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
shared = "--hide" not in sys.argv
settings = Path(os.environ["APPDATA"]) / "GalGameTranslate" / "gui.ini"
settings.parent.mkdir(parents=True, exist_ok=True)
settings.write_text(f"[General]\nshared={str(shared).lower()}\n")
process = subprocess.Popen([str(folder / "GalGame翻譯器.exe")], cwd=folder)
window = Desktop(backend="uia").window(title="GalGame 翻譯器", control_type="Window")


def shot(name):
    ImageGrab.grab().save(output / f"{name}.png")


def control(title, kind="Button"):
    return window.child_window(title=title, control_type=kind)


def find(name):
    """依物件名稱尋找：source 是日文原文，translation 是譯文。"""
    return next(item for item in window.descendants()
                if item.element_info.automation_id.endswith(name))


def read(name):
    item = find(name)
    edit = item.element_info.control_type == "Edit"
    return item.iface_value.CurrentValue if edit else item.window_text()


def overlays():
    """目前看得到的譯文視窗，由上到下。"""
    found = Desktop(backend="win32").windows(title="GalGame 譯文", visible_only=True)
    return sorted((item.rectangle() for item in found), key=lambda area: area.top)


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
    shot("1-start")
    for item in window.descendants():
        print(item.element_info.control_type, item.element_info.automation_id, item.window_text())
    control("輕量", "CheckBox").click_input()  # 選最小的模型，節省測試時間
    print("自動選到的視窗：", control("遊戲視窗", "ComboBox").wrapper_object().selected_text(),
          flush=True)
    control("開始翻譯").click_input()  # 會自動下載、啟動模型，再開始翻譯
    time.sleep(3)
    shot("2-download")
    wait(lambda: "切回遊戲" in read("translation"), 600, "下載並啟動模型")

    def play(expected, name):
        wait(lambda: expected in read("source") and len(read("translation")) > 3
             and "切回" not in read("translation"), 180, f"自動翻譯：{expected}")
        time.sleep(2)
        print(read("source"), "=>", read("translation"), overlays(), flush=True)
        assert overlays(), "沒有顯示譯文視窗"
        area = overlays()[0]
        if area.top < 400:  # 譯文底色很暗，遊戲在這個高度是藍色
            pixel = ImageGrab.grab().getpixel((area.left + 6, area.top + 20))
            assert (pixel[2] < 100) == shared, f"分享螢幕時的譯文顯示不符合設定：{pixel}"
            print("OK 分享螢幕時", "看得到譯文" if shared else "看不到譯文", flush=True)
        shot(name)

    game.set_focus()
    play("駅前で待ってるね", "3-live")
    game.click_input(coords=(300, 420))
    play("教室を出ていった", "4-next")
    game.click_input(coords=(300, 420))
    play("一緒に帰ろうか？", "5-next")
    game.click_input(coords=(300, 420))
    wait(lambda: "どこに寄っていく" in read("source"), 60, "讀到選項前的對白")
    wait(lambda: len(overlays()) == 4, 60, "三個選項與一句字幕都有譯文視窗")
    wait(lambda: read("translation").count("\n") == 2 and "…" not in read("translation"), 60,
         "翻譯選項")
    print("選項 =>", read("translation").split("\n"), overlays(), flush=True)
    shot("6-choices")
    game.click_input(coords=(300, 420))
    wait(lambda: len(overlays()) == 1 and "待ってるね" in read("source"), 60, "選項消失後譯文跟著消失")

    window.set_focus()
    time.sleep(1)
    assert not overlays(), "離開遊戲後譯文沒有隱藏"
    shot("7-back")
    control("停止翻譯").click_input()
    wait(lambda: control("開始翻譯").exists(), 10, "停止翻譯")
    find("source").click_input()
    send_keys("^a先輩、今日も一緒に帰りませんか？{ENTER}")
    wait(lambda: "先輩" in read("source") and "回" in read("translation")
         and "切回" not in read("translation"), 60, "手動翻譯")
    print(read("source"), "=>", read("translation"), flush=True)
    shot("8-typed")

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
