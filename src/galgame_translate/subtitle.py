"""在整個遊戲畫面中自動找出字幕，略過選單與按鈕文字。"""

import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
JAPANESE = re.compile(r"[ぁ-ゖァ-ヺ々一-鿿]")
LETTER = re.compile(r"\w")
PUNCTUATION = re.compile(r"[「」『』（）()。、…！？!?]")

Box = tuple[int, int, int, int]  # 左, 上, 右, 下（像素）


@dataclass(frozen=True)
class Line:
    text: str
    box: Box
    size: float  # 字的大小

    @property
    def japanese(self) -> int:
        return len(JAPANESE.findall(self.text))


@dataclass(frozen=True)
class Subtitle:
    text: str
    box: Box


@dataclass(frozen=True)
class Scene:
    """同一個畫面上的字幕與選項。"""

    subtitle: Subtitle | None = None
    choices: tuple[Subtitle, ...] = ()


def to_lines(results: list[dict]) -> list[Line]:
    """把 MeikiOCR 的結果轉成橫書文字行。"""
    lines = []
    for item in results:
        boxes = [char["bbox"] for char in item["chars"]]
        if not boxes or item.get("is_vertical"):
            continue
        left, top, right, bottom = zip(*boxes)
        heights = sorted(b - t for t, b in zip(top, bottom))
        box = (min(left), min(top), max(right), max(bottom))
        # 標點與小字較矮，取較大的字代表整行
        lines.append(Line(item["text"], box, max(1, heights[len(heights) * 3 // 4])))
    return lines


def _together(a: Line, b: Line) -> bool:
    """兩行字大小相近、上下相鄰或同一列，就當成同一段。"""
    big, small = max(a.size, b.size), min(a.size, b.size)
    if big > small * 1.45:
        return False
    across = max(a.box[0], b.box[0]) - min(a.box[2], b.box[2])  # 負數代表左右重疊
    down = max(a.box[1], b.box[1]) - min(a.box[3], b.box[3])
    return (across < 0 and down < big * 2.6) or (down < -small * 0.5 and across < big * 3)


def _is_name(line: Line) -> bool:
    return line.japanese <= 8 and not PUNCTUATION.search(line.text)


def _score(group: list[Line]) -> float:
    total = sum(line.japanese * line.size for line in group)
    # 有標點才像句子，避免把人名欄或按鈕當成字幕
    return total * (3 if any(PUNCTUATION.search(line.text) for line in group) else 1)


def _union(lines: list[Line]) -> Box:
    left, top, right, bottom = zip(*(line.box for line in lines))
    return min(left), min(top), max(right), max(bottom)


def _join(name: str, body: str) -> str:
    """OCR 常漏掉細小的上引號，依人名與下引號補回。"""
    if name:
        return f"{name}「{body.strip('「」')}」"
    return "「" + body if body.count("」") > body.count("「") else body


def _find_choices(lines: list[Line], width: int) -> list[Line]:
    """選項是畫面中央一列一列、字一樣大、間隔比內文行距寬的短句。"""
    def crowded(line: Line) -> bool:
        """上下緊貼著一樣大的文字，代表是多行內文的其中一行。"""
        return any(
            other is not line and max(line.size, other.size) < min(line.size, other.size) * 1.45
            and min(line.box[2], other.box[2]) > max(line.box[0], other.box[0])
            and max(line.box[1], other.box[1]) - min(line.box[3], other.box[3]) < line.size * 0.9
            for other in lines)

    middle = [
        line for line in lines
        if line.japanese >= 2 and not crowded(line)
        and abs((line.box[0] + line.box[2]) / 2 - width / 2) < width * 0.22
    ]
    middle.sort(key=lambda line: line.box[1])
    best: list[Line] = []
    for start, first in enumerate(middle):
        run, step = [first], 0.0
        for line in middle[start + 1:]:
            last = run[-1]
            size = max(last.size, line.size)
            gap = line.box[1] - last.box[3]
            pitch = (line.box[1] + line.box[3] - last.box[1] - last.box[3]) / 2
            aligned = min(
                abs(line.box[0] - last.box[0]),
                abs(line.box[0] + line.box[2] - last.box[0] - last.box[2]) / 2) < size
            if (aligned and size < min(last.size, line.size) * 1.3
                    and size * 0.9 < gap < size * 6
                    and (not step or abs(pitch - step) < step * 0.25)):
                run.append(line)
                step = step or pitch
        if len(run) > len(best):
            best = run
    return best if len(best) >= 2 else []


def find(lines: list[Line], width: int) -> Scene:
    """日文字最多的一段就是字幕。完全沒有假名的段落視為介面文字。"""
    lines = [
        line for line in lines
        if line.japanese and line.japanese * 2 >= len(LETTER.findall(line.text))
    ]
    choices = _find_choices(lines, width)
    subtitle = _find_subtitle([line for line in lines if line not in choices])
    if subtitle and not PUNCTUATION.search(subtitle.text) and choices:
        subtitle = None  # 出現選項時，剩下沒有標點的多半是按鈕
    return Scene(subtitle, tuple(Subtitle(_full_width(c.text), c.box) for c in choices))


def _full_width(text: str) -> str:
    return text.translate({ord("?"): "？", ord("!"): "！"})  # MeikiOCR 一律輸出半形


def _find_subtitle(lines: list[Line]) -> Subtitle | None:
    groups: list[list[Line]] = []
    for line in lines:
        near = [g for g in groups if any(_together(line, other) for other in g)]
        groups = [g for g in groups if g not in near] + [[line, *(x for g in near for x in g)]]
    groups = [g for g in groups if any(KANA.search(line.text) for line in g)]
    if not groups:
        return None
    best = max(groups, key=_score)
    if sum(line.japanese for line in best) < 2:
        return None
    rows: list[list[Line]] = []
    for line in sorted(best, key=lambda item: (item.box[1] + item.box[3]) / 2):
        middle = (line.box[1] + line.box[3]) / 2
        if rows and middle < rows[-1][0].box[3] - line.size * 0.2:
            rows[-1].append(line)
        else:
            rows.append([line])
    for row in rows:
        row.sort(key=lambda item: item.box[0])

    name = None
    if len(rows) > 1 and len(rows[0]) == 1 and _is_name(rows[0][0]):
        name = rows.pop(0)[0]
    body = [line for row in rows for line in row]
    left, top, right, bottom = _union(body)
    if not name:
        # 人名欄的字通常大小不同，另外在字幕正上方或左上方尋找
        size = body[0].size
        above = [
            line for line in lines
            if line not in best and _is_name(line)
            and -size * 0.5 < top - line.box[3] < size * 3
            and line.box[0] < left + size * 4 and left - line.box[2] < size * 4
        ]
        if above:
            name = max(above, key=lambda line: line.box[3])
    text = _join(name.text if name else "", "".join(line.text for line in body))
    return Subtitle(_full_width(text), _union([*body, name] if name else body))


def recognizer(ocr) -> Callable[[np.ndarray], Scene]:
    return lambda image: find(to_lines(ocr.run_ocr(image)), image.shape[1])


def _similar(a: str, b: str) -> bool:
    """背景會動時，同一句偶爾會差一個字，不重複翻譯。"""
    return a == b or (
        min(len(a), len(b)) >= 10 and abs(len(a) - len(b)) <= 1
        and difflib.SequenceMatcher(None, a, b).ratio() >= 0.9)


class _Settled:
    """同一組文字連續出現幾次才算顯示完畢，而且只回報一次。"""

    def __init__(self, settle: int):
        self._settle = settle
        self._count = 0
        self._current: tuple[str, ...] = ()
        self._reported: tuple[str, ...] = ()

    @staticmethod
    def _same(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
        return len(a) == len(b) and all(map(_similar, a, b))

    def feed(self, texts: tuple[str, ...]) -> bool:
        # 逐字顯示時長度會變，要等到連續兩次一樣長才算顯示完畢
        if not self._same(texts, self._current) or [*map(len, texts)] != [*map(len, self._current)]:
            self._count = 0
        self._current = texts
        self._count += 1
        # 換頁時文字會短暫消失，多等一下再清掉譯文
        needed = self._settle if texts else self._settle + 2
        if self._count < needed or self._same(texts, self._reported):
            return False
        self._reported = texts
        return True


@dataclass(frozen=True)
class Update:
    """有變化的部分才有值。字幕消失是空的 Subtitle，選項消失是空的 tuple。"""

    subtitle: Subtitle | None = None
    choices: tuple[Subtitle, ...] | None = None


class Watcher:
    """持續輸入畫面，文字顯示完畢才回報一次。畫面沒變時不重跑 OCR。"""

    RECHECK = 12  # 就算沒有明顯變化，每隔幾次仍重新辨識
    ELSEWHERE = 3  # 文字以外的地方有變化時，最多每隔幾次辨識一次

    def __init__(self, recognize: Callable[[np.ndarray], Scene], settle: int = 2):
        self._recognize = recognize
        self._seen: np.ndarray | None = None
        self._age = 0
        self._subtitle = _Settled(settle)
        self._choices = _Settled(settle)
        self.current = Scene()

    def feed(self, image: np.ndarray) -> Update:
        self._age += 1
        small = image[::4, ::4].astype(np.int16).mean(axis=2)
        if self._changed(small):
            self._seen, self._age = small, 0
            self.current = self._recognize(image)
        subtitle, choices = self.current.subtitle, self.current.choices
        new_subtitle = self._subtitle.feed((subtitle.text,) if subtitle else ())
        new_choices = self._choices.feed(tuple(choice.text for choice in choices))
        return Update(
            (subtitle or Subtitle("", (0, 0, 0, 0))) if new_subtitle else None,
            choices if new_choices else None)

    def _changed(self, small: np.ndarray) -> bool:
        if self._seen is None or self._seen.shape != small.shape or self._age >= self.RECHECK:
            return True
        different = np.abs(small - self._seen) > 24
        subtitle = self.current.subtitle
        shown = [*self.current.choices, *([subtitle] if subtitle else [])]
        if not shown or self._age >= self.ELSEWHERE:
            return bool(different.mean() > 0.0005)
        for item in shown:  # 文字那幾列一有變化就立刻重讀，其他地方可能只是背景在動
            _, top, _, bottom = item.box
            extra = max(20, (bottom - top) // 2)
            rows = different[max(0, top - extra) // 4:(bottom + extra) // 4 + 1]
            if rows.mean() > 0.0005:
                return True
        return False
