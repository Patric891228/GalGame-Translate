"""即時翻譯：擷取字幕區、等文字顯示完畢、辨識、翻譯，再交給覆蓋視窗顯示。"""

from collections.abc import Callable

CONTEXT_LINES = 3
SETTLE_READS = 2


class TextWatcher:
    """遊戲文字會逐字浮現，連續幾次辨識結果相同才算一句顯示完畢。"""

    def __init__(self, recognize: Callable, settle: int = SETTLE_READS):
        self._recognize = recognize
        self._settle = settle
        self._image = None
        self._text = ""
        self._count = 0
        self._reported = ""

    def feed(self, image) -> str | None:
        """輸入最新畫面。有新的完整句子時回傳文字，字幕消失時回傳空字串，其餘回傳 None。"""
        data = image.tobytes()
        if data != self._image:
            self._image = data
            text = self._recognize(image).strip()
            if text != self._text:
                self._text, self._count = text, 0
        self._count += 1
        if self._count < self._settle or self._text == self._reported:
            return None
        self._reported = self._text
        return self._text


class Translator:
    """附上前文翻譯，並記住翻過的句子。"""

    def __init__(self, translate: Callable[[str, list[tuple[str, str]]], str]):
        self._translate = translate
        self._cache: dict[str, str] = {}
        self._history: list[tuple[str, str]] = []

    def __call__(self, text: str) -> str:
        if self._history and text.startswith(self._history[-1][0]):
            self._history.pop()  # 上次只讀到半句，或是同一句
        if text not in self._cache:
            self._cache[text] = self._translate(text, self._history[-CONTEXT_LINES:])
        result = self._cache[text]
        self._history = [*self._history[-CONTEXT_LINES:], (text, result)]
        return result

    def choice(self, text: str) -> str:
        """翻譯選項：參考前文，但不算進劇情。"""
        if text not in self._cache:
            self._cache[text] = self._translate(text, self._history[-CONTEXT_LINES:])
        return self._cache[text]
