"""讀取 X11 視窗的位置與畫面。

Wayland 桌面上的 Wine / Proton 遊戲預設經由 XWayland 執行，同樣適用，不需要授權視窗。
只擷取遊戲視窗本身，所以不會拍到蓋在上面的譯文。原生 Wayland 視窗不會出現在清單中。
"""

import ctypes
import ctypes.util
from ctypes import POINTER, byref, c_char_p, c_int, c_long, c_uint, c_ulong, c_void_p
from dataclasses import dataclass

_ZPIXMAP = 2
_IS_VIEWABLE = 2
_ANY_TYPE = 0


class X11Error(RuntimeError):
    pass


@dataclass(frozen=True)
class Window:
    id: int
    title: str
    x: int
    y: int
    width: int
    height: int


class _XImage(ctypes.Structure):
    _fields_ = [
        ("width", c_int), ("height", c_int), ("xoffset", c_int), ("format", c_int),
        ("data", c_void_p), ("byte_order", c_int), ("bitmap_unit", c_int),
        ("bitmap_bit_order", c_int), ("bitmap_pad", c_int), ("depth", c_int),
        ("bytes_per_line", c_int), ("bits_per_pixel", c_int),
    ]  # 後面的欄位用不到


class _XWindowAttributes(ctypes.Structure):
    _fields_ = [
        ("x", c_int), ("y", c_int), ("width", c_int), ("height", c_int),
        ("border_width", c_int), ("depth", c_int), ("visual", c_void_p), ("root", c_ulong),
        ("c_class", c_int), ("bit_gravity", c_int), ("win_gravity", c_int),
        ("backing_store", c_int), ("backing_planes", c_ulong), ("backing_pixel", c_ulong),
        ("save_under", c_int), ("colormap", c_ulong), ("map_installed", c_int),
        ("map_state", c_int), ("all_event_masks", c_long), ("your_event_mask", c_long),
        ("do_not_propagate_mask", c_long), ("override_redirect", c_int), ("screen", c_void_p),
    ]


# 視窗可能隨時關閉。Xlib 預設的錯誤處理會直接結束程式，因此改為忽略，由回傳值判斷失敗
_ERROR_HANDLER = ctypes.CFUNCTYPE(c_int, c_void_p, c_void_p)(lambda *_: 0)


def _load():
    name = ctypes.util.find_library("X11")
    if not name:
        raise X11Error("找不到 libX11，請先安裝（Ubuntu：sudo apt install libx11-6）")
    lib = ctypes.CDLL(name)
    signatures = {
        "XInitThreads": (c_int, []),
        "XSetErrorHandler": (c_void_p, [c_void_p]),
        "XOpenDisplay": (c_void_p, [c_char_p]),
        "XCloseDisplay": (c_int, [c_void_p]),
        "XDefaultRootWindow": (c_ulong, [c_void_p]),
        "XInternAtom": (c_ulong, [c_void_p, c_char_p, c_int]),
        "XFree": (c_int, [c_void_p]),
        "XDestroyImage": (c_int, [POINTER(_XImage)]),
        "XGetWindowAttributes": (c_int, [c_void_p, c_ulong, POINTER(_XWindowAttributes)]),
        "XTranslateCoordinates": (c_int, [
            c_void_p, c_ulong, c_ulong, c_int, c_int,
            POINTER(c_int), POINTER(c_int), POINTER(c_ulong)]),
        "XGetWindowProperty": (c_int, [
            c_void_p, c_ulong, c_ulong, c_long, c_long, c_int, c_ulong, POINTER(c_ulong),
            POINTER(c_int), POINTER(c_ulong), POINTER(c_ulong), POINTER(c_void_p)]),
        "XGetImage": (POINTER(_XImage), [
            c_void_p, c_ulong, c_int, c_int, c_uint, c_uint, c_ulong, c_int]),
    }
    for function, (result, arguments) in signatures.items():
        getattr(lib, function).restype = result
        getattr(lib, function).argtypes = arguments
    lib.XInitThreads()
    return lib


class X11:
    """一條 X11 連線。每個執行緒請各自建立。"""

    def __init__(self):
        self._lib = _load()
        self._display = self._lib.XOpenDisplay(None)
        if not self._display:
            raise X11Error("無法連線到 X11，Wayland 桌面需要安裝並啟用 XWayland")
        self._lib.XSetErrorHandler(ctypes.cast(_ERROR_HANDLER, c_void_p))
        self._root = self._lib.XDefaultRootWindow(self._display)

    def close(self) -> None:
        if self._display:
            self._lib.XCloseDisplay(self._display)
            self._display = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _property(self, window: int, name: str) -> bytes | list[int]:
        """32 位元的屬性回傳整數清單，其餘回傳 bytes；不存在時為空。"""
        atom = self._lib.XInternAtom(self._display, name.encode(), False)
        kind, fmt, count, left, data = c_ulong(), c_int(), c_ulong(), c_ulong(), c_void_p()
        status = self._lib.XGetWindowProperty(
            self._display, window, atom, 0, 4096, False, _ANY_TYPE,
            byref(kind), byref(fmt), byref(count), byref(left), byref(data),
        )
        if status != 0 or not data.value:
            return b""
        try:
            if fmt.value == 32:  # Xlib 以 C long 存放
                return list((c_ulong * count.value).from_address(data.value))
            return ctypes.string_at(data.value, count.value * fmt.value // 8)
        finally:
            self._lib.XFree(data)

    def window(self, window_id: int) -> Window | None:
        """取得視窗目前的位置；已關閉或最小化時回傳 None。"""
        info = _XWindowAttributes()
        if not self._lib.XGetWindowAttributes(self._display, window_id, byref(info)):
            return None
        if info.map_state != _IS_VIEWABLE:
            return None
        x, y, child = c_int(), c_int(), c_ulong()
        if not self._lib.XTranslateCoordinates(
            self._display, window_id, self._root, 0, 0, byref(x), byref(y), byref(child)
        ):
            return None
        title = self._property(window_id, "_NET_WM_NAME") or self._property(window_id, "WM_NAME")
        text = title.decode("utf-8", "replace") if isinstance(title, bytes) else ""
        return Window(window_id, text, x.value, y.value, info.width, info.height)

    def windows(self) -> list[Window]:
        found = (self.window(i) for i in self._property(self._root, "_NET_CLIENT_LIST") or [])
        return [w for w in found if w]

    def exists(self, window_id: int) -> bool:
        return window_id in (self._property(self._root, "_NET_CLIENT_LIST") or [])

    def active_window(self) -> int:
        """目前使用中的視窗；焦點在原生 Wayland 視窗時為 0。"""
        value = self._property(self._root, "_NET_ACTIVE_WINDOW")
        return value[0] if isinstance(value, list) and value else 0

    def capture(self, window: Window, crop=(0.0, 0.0, 1.0, 1.0)):
        """擷取視窗的一部分，回傳 BGR 陣列；視窗剛好關閉或縮小時回傳 None。"""
        import numpy as np

        left, top = int(crop[0] * window.width), int(crop[1] * window.height)
        width = min(int(crop[2] * window.width), window.width - left)
        height = min(int(crop[3] * window.height), window.height - top)
        if width < 1 or height < 1:
            return None
        pointer = self._lib.XGetImage(
            self._display, window.id, left, top, width, height, 0xFFFFFFFF, _ZPIXMAP
        )
        if not pointer:
            return None
        try:
            image = pointer.contents
            if image.bits_per_pixel != 32 or image.byte_order != 0:
                raise X11Error(f"不支援的畫面格式：每像素 {image.bits_per_pixel} 位元")
            size = image.bytes_per_line * height
            buffer = (ctypes.c_ubyte * size).from_address(image.data)
            rows = np.frombuffer(buffer, np.uint8).reshape(height, image.bytes_per_line)
            return rows[:, : width * 4].reshape(height, width, 4)[:, :, :3].copy()
        finally:
            self._lib.XDestroyImage(pointer)


def find_window(windows: list[Window], query: str) -> Window:
    """以視窗編號（例如 0x600007）或標題的一部分尋找視窗。"""
    try:
        number = int(query, 0)
    except ValueError:
        number = None
    matches = [w for w in windows if w.id == number]
    matches = matches or [w for w in windows if query.casefold() in w.title.casefold()]
    if not matches:
        raise ValueError(f"找不到視窗：{query}（用 windows 指令查看可用的視窗）")
    if len(matches) > 1:
        names = "、".join(f"{w.id:#x} {w.title}" for w in matches)
        raise ValueError(f"有多個視窗符合，請改用編號：{names}")
    return matches[0]
