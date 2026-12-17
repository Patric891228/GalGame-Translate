"""在 Windows 上實際操作打包後的圖形介面：下載、啟動、翻譯文字、翻譯截圖。"""

import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageGrab
from pywinauto import Desktop, mouse
from pywinauto.keyboard import send_keys

folder, output = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
output.mkdir(parents=True, exist_ok=True)
process = subprocess.Popen([str(folder / "GalGame翻譯器.exe")], cwd=folder)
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
    shot("1-start")
    control("下載").click_input()
    time.sleep(4)
    shot("2-download")
    wait(lambda: control("停止").exists(), 600, "下載並啟動模型")

    for c in window.descendants():
        print(c.element_info.control_type, c.element_info.class_name, c.window_text(), flush=True)
    editor(0).click_input()
    send_keys("先輩、今日も一緒に帰りませんか？")
    wait(lambda: "先輩" in read(0), 20, "輸入日文")
    control("翻譯").click_input()
    wait(lambda: read(1), 120, "翻譯文字")
    print(read(1), flush=True)
    shot("3-text")

    image = Image.new("RGB", (1280, 720), "#334466")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 520, 1280, 720), fill="#101020")
    draw.text((100, 580), "明日の放課後、駅前で待ってるね。", "white",
              ImageFont.truetype("C:/Windows/Fonts/msgothic.ttc", 44))
    image.save(output / "input.png")
    subprocess.run(["powershell", "-STA", "-Command",
                    "Add-Type -AssemblyName System.Windows.Forms,System.Drawing;"
                    "[Windows.Forms.Clipboard]::SetImage([Drawing.Image]::FromFile("
                    f"'{output / 'input.png'}'))"], check=True)
    window.set_focus()
    control("貼上截圖").click_input()
    time.sleep(1)
    # 截圖區在「開啟截圖」按鈕上方、模型卡片下方，依 16:9 算出圖片位置
    top = combo.rectangle().bottom + 14 + 14
    bottom = control("開啟截圖…").rectangle().top - 14
    frame = window.rectangle()
    center = (frame.left + frame.right) // 2
    height = bottom - top
    width = height * 16 // 9
    mouse.press(coords=(center - width * 45 // 100, top + height * 76 // 100))
    for step in range(1, 11):
        mouse.move(coords=(center - width * 45 // 100 + width * 9 * step // 100,
                           top + height * 76 // 100 + height * 18 * step // 1000))
        time.sleep(0.05)
    mouse.release(coords=(center + width * 45 // 100, top + height * 94 // 100))
    wait(lambda: "放課後" in read(0), 180, "辨識截圖")
    wait(lambda: read(1), 120, "翻譯截圖")
    print(read(0), "=>", read(1), flush=True)
    shot("4-image")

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
    if process.poll() is None:
        process.kill()
