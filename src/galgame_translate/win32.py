"""Windows：列出視窗、擷取遊戲畫面。座標一律使用實際像素。"""

import ctypes
import os
from ctypes import wintypes
from dataclasses import dataclass

import numpy as np

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
dwmapi = ctypes.WinDLL("dwmapi")

HANDLE = ctypes.c_void_p
EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def _declare(library, name, result, *arguments):
    function = getattr(library, name)
    function.restype, function.argtypes = result, arguments
    return function


EnumWindows = _declare(user32, "EnumWindows", wintypes.BOOL, EnumProc, wintypes.LPARAM)
IsWindow = _declare(user32, "IsWindow", wintypes.BOOL, wintypes.HWND)
IsWindowVisible = _declare(user32, "IsWindowVisible", wintypes.BOOL, wintypes.HWND)
IsIconic = _declare(user32, "IsIconic", wintypes.BOOL, wintypes.HWND)
GetWindowTextW = _declare(
    user32, "GetWindowTextW", ctypes.c_int, wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
GetClassNameW = _declare(
    user32, "GetClassNameW", ctypes.c_int, wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
GetWindowThreadProcessId = _declare(
    user32, "GetWindowThreadProcessId", wintypes.DWORD, wintypes.HWND,
    ctypes.POINTER(wintypes.DWORD))
GetForegroundWindow = _declare(user32, "GetForegroundWindow", wintypes.HWND)
GetClientRect = _declare(
    user32, "GetClientRect", wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT))
ClientToScreen = _declare(
    user32, "ClientToScreen", wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.POINT))
SetWindowDisplayAffinity = _declare(
    user32, "SetWindowDisplayAffinity", wintypes.BOOL, wintypes.HWND, wintypes.DWORD)
GetDC = _declare(user32, "GetDC", HANDLE, wintypes.HWND)
ReleaseDC = _declare(user32, "ReleaseDC", ctypes.c_int, wintypes.HWND, HANDLE)
CreateCompatibleDC = _declare(gdi32, "CreateCompatibleDC", HANDLE, HANDLE)
DeleteDC = _declare(gdi32, "DeleteDC", wintypes.BOOL, HANDLE)
CreateCompatibleBitmap = _declare(
    gdi32, "CreateCompatibleBitmap", HANDLE, HANDLE, ctypes.c_int, ctypes.c_int)
SelectObject = _declare(gdi32, "SelectObject", HANDLE, HANDLE, HANDLE)
DeleteObject = _declare(gdi32, "DeleteObject", wintypes.BOOL, HANDLE)
BitBlt = _declare(
    gdi32, "BitBlt", wintypes.BOOL, HANDLE, *[ctypes.c_int] * 4, HANDLE,
    ctypes.c_int, ctypes.c_int, wintypes.DWORD)
GetDIBits = _declare(
    gdi32, "GetDIBits", ctypes.c_int, HANDLE, HANDLE, wintypes.UINT, wintypes.UINT,
    ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT)
DwmGetWindowAttribute = _declare(
    dwmapi, "DwmGetWindowAttribute", ctypes.c_long, wintypes.HWND, wintypes.DWORD,
    ctypes.c_void_p, wintypes.DWORD)

SRCCOPY = 0x00CC0020
DWMWA_CLOAKED = 14
WDA_EXCLUDEFROMCAPTURE = 0x11
SHELL = {"Progman", "WorkerW", "Shell_TrayWnd", "Windows.UI.Core.CoreWindow"}


class BitmapInfo(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("width", wintypes.LONG), ("height", wintypes.LONG),
        ("planes", wintypes.WORD), ("bits", wintypes.WORD), ("compression", wintypes.DWORD),
        ("image_size", wintypes.DWORD), ("x_ppm", wintypes.LONG), ("y_ppm", wintypes.LONG),
        ("used", wintypes.DWORD), ("important", wintypes.DWORD), ("colors", wintypes.DWORD * 3),
    ]


@dataclass(frozen=True)
class Window:
    id: int
    title: str


def windows() -> list[Window]:
    """其他程式的視窗，最近使用的排在前面。"""
    found = []

    def visit(handle, _):
        title, kind = ctypes.create_unicode_buffer(256), ctypes.create_unicode_buffer(256)
        owner, cloaked = wintypes.DWORD(), wintypes.DWORD()
        GetWindowTextW(handle, title, 256)
        GetClassNameW(handle, kind, 256)
        GetWindowThreadProcessId(handle, ctypes.byref(owner))
        DwmGetWindowAttribute(handle, DWMWA_CLOAKED, ctypes.byref(cloaked), 4)
        area = rect(handle)
        if (IsWindowVisible(handle) and title.value and not cloaked.value
                and owner.value != os.getpid() and kind.value not in SHELL
                and area and area[2] >= 320 and area[3] >= 200):
            found.append(Window(handle, title.value))
        return True

    EnumWindows(EnumProc(visit), 0)
    return found


def exists(handle: int) -> bool:
    return bool(IsWindow(handle))


def is_active(handle: int) -> bool:
    return GetForegroundWindow() == handle


def rect(handle: int) -> tuple[int, int, int, int] | None:
    """視窗內容區的左、上、寬、高。最小化時回傳 None。"""
    size, origin = wintypes.RECT(), wintypes.POINT()
    if IsIconic(handle) or not GetClientRect(handle, ctypes.byref(size)):
        return None
    ClientToScreen(handle, ctypes.byref(origin))
    if size.right <= 0 or size.bottom <= 0:
        return None
    return origin.x, origin.y, size.right, size.bottom


def capture(area: tuple[int, int, int, int]) -> np.ndarray:
    """擷取螢幕上的範圍，回傳 BGR 圖片。"""
    x, y, width, height = area
    screen = GetDC(None)
    memory = CreateCompatibleDC(screen)
    bitmap = CreateCompatibleBitmap(screen, width, height)
    try:
        previous = SelectObject(memory, bitmap)
        copied = BitBlt(memory, 0, 0, width, height, screen, x, y, SRCCOPY)
        SelectObject(memory, previous)
        info = BitmapInfo(size=40, width=width, height=-height, planes=1, bits=32)
        pixels = np.empty((height, width, 4), np.uint8)
        if not copied or not GetDIBits(
                memory, bitmap, 0, height, pixels.ctypes.data, ctypes.byref(info), 0):
            raise OSError("無法擷取遊戲畫面")
    finally:
        DeleteObject(bitmap)
        DeleteDC(memory)
        ReleaseDC(None, screen)
    return np.ascontiguousarray(pixels[:, :, :3])


def set_capturable(handle: int, capturable: bool) -> bool:
    """分享螢幕與錄影時看不看得到這個視窗。Windows 10 2004 以前無法隱藏，會回傳 False。"""
    return bool(SetWindowDisplayAffinity(handle, 0 if capturable else WDA_EXCLUDEFROMCAPTURE))


def is_visible(handle: int) -> bool:
    return bool(IsWindowVisible(handle))
