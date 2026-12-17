"""外觀：配色、字型、樣式表與黃昏背景。主視窗仿照文字冒險遊戲的畫面。"""

import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (
    QColor, QFont, QFontDatabase, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap,
)

INK = "#151126"
PANEL = "#211B3D"
RAISED = "#30285A"
LINE = "#4A4080"
TEXT = "#F6F2FC"
DIM = "#BBB2DA"
SAKURA = "#F7A8C4"
SUNSET = "#F2A07B"
LEAF = "#93E0B8"

FAMILIES = ["Huninn", "Yu Gothic UI", "Microsoft JhengHei UI", "Noto Sans CJK TC"]

STYLE = f"""
QWidget {{ color: {TEXT}; font-size: 15px; }}
QWidget#page {{ background: {INK}; }}
QLabel#translation {{ font-size: 24px; }}
QLabel#note {{ color: {DIM}; font-size: 13px; }}
QLineEdit#source {{ background: transparent; border: 0; border-bottom: 1px solid transparent;
    color: {DIM}; font-size: 15px; padding: 3px 0; selection-background-color: {SAKURA};
    selection-color: {INK}; }}
QLineEdit#source:hover {{ border-bottom-color: {LINE}; }}
QLineEdit#source:focus {{ border-bottom-color: {SAKURA}; color: {TEXT}; }}
QComboBox {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px;
    padding: 0 38px 0 14px; min-height: 44px; }}
QComboBox:hover, QComboBox:focus {{ border-color: {SAKURA}; }}
QComboBox:disabled {{ color: {DIM}; border-color: {PANEL}; }}
QComboBox::drop-down {{ border: 0; width: 0; }}
QComboBox::down-arrow {{ image: none; }}
QAbstractItemView, QMenu {{ background: {PANEL}; border: 1px solid {LINE}; padding: 6px; outline: 0;
    selection-background-color: {RAISED}; selection-color: {TEXT}; }}
QMenu::item {{ padding: 9px 28px 9px 30px; border-radius: 8px; }}
QMenu::item:selected {{ background: {RAISED}; }}
QMenu::item:disabled {{ color: #81789F; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 6px 8px; }}
QFrame#tiers {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px; }}
QPushButton {{ border: 0; border-radius: 12px; padding: 0 18px; min-height: 44px;
    background: {RAISED}; }}
QPushButton:hover {{ background: {LINE}; }}
QPushButton:focus {{ border: 2px solid {SAKURA}; }}
QPushButton[tier="true"] {{ background: transparent; color: {DIM}; border-radius: 9px;
    min-height: 36px; padding: 0 15px; }}
QPushButton[tier="true"]:hover {{ color: {TEXT}; }}
QPushButton[tier="true"]:checked {{ background: {RAISED}; color: {TEXT}; }}
QPushButton#primary {{ background: {SAKURA}; color: {INK}; font-size: 17px; min-width: 118px; }}
QPushButton#primary:hover {{ background: #FFC3D8; }}
QPushButton#primary:focus {{ border: 2px solid {TEXT}; }}
QPushButton#primary[active="true"] {{ background: {RAISED}; color: {TEXT}; }}
QPushButton#primary:disabled {{ background: {PANEL}; color: #81789F; }}
QPushButton#more {{ padding: 0; min-width: 44px; }}
QPushButton#more::menu-indicator {{ image: none; width: 0; }}
QMessageBox {{ background: {PANEL}; }}
QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {LINE}; padding: 4px; }}
"""


def load_font() -> None:
    """打包版附有粉圓體；直接從原始碼執行時改用系統字型。"""
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    path = root / "fonts" / "Huninn-Regular.ttf"
    if path.is_file():
        QFontDatabase.addApplicationFont(str(path))


def font(pixels: int) -> QFont:
    result = QFont()
    result.setFamilies(FAMILIES)
    result.setPixelSize(pixels)
    return result


def icon() -> QIcon:
    pixmap = QPixmap(128, 128)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(SAKURA))
    bubble = QPainterPath()
    bubble.addRoundedRect(QRectF(6, 10, 116, 92), 30, 30)
    tail = QPainterPath(QPointF(34, 92))
    tail.lineTo(30, 124)
    tail.lineTo(66, 98)
    painter.drawPath(bubble.united(tail))
    painter.setPen(QColor(INK))
    painter.setFont(font(68))
    painter.drawText(QRect(6, 10, 116, 92), Qt.AlignmentFlag.AlignCenter, "譯")
    painter.end()
    return QIcon(pixmap)


def paint_dusk(painter: QPainter, area: QRect) -> None:
    """放學後的頂樓：夕陽、街景與圍欄。"""
    x, y, width, height = area.x(), area.y(), area.width(), area.height()
    sky = QLinearGradient(0, y, 0, y + height * 0.72)
    for stop, color in ((0, "#2B2555"), (0.42, "#714B85"), (0.75, "#D9788A"), (1, "#FFC18F")):
        sky.setColorAt(stop, QColor(color))
    painter.fillRect(area, sky)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    sun = QPointF(x + width * 0.72, y + height * 0.47)
    for radius, alpha in ((0.17, 26), (0.115, 45), (0.07, 235)):
        painter.setBrush(QColor(255, 226, 178, alpha))
        painter.drawEllipse(sun, height * radius, height * radius)
    for left, top, long, thick in ((0.06, 0.2, 0.26, 0.014), (0.14, 0.235, 0.2, 0.01),
                                   (0.5, 0.15, 0.2, 0.012), (0.76, 0.28, 0.2, 0.012)):
        painter.setBrush(QColor(255, 205, 205, 60))
        painter.drawRoundedRect(
            QRectF(x + width * left, y + height * top, width * long, height * thick),
            height * thick / 2, height * thick / 2)
    horizon = y + height * 0.66
    for color, seed, tallest in (("#8A4F7C", 5, 0.17), ("#54386F", 3, 0.11)):
        painter.setBrush(QColor(color))
        left, step = float(x), 0
        while left < x + width:
            step += 1
            wide = width * (0.035 + (step * step * seed * 7 + step) % 11 / 260)
            tall = height * tallest * (0.35 + (step * step * step * seed + step * 5) % 13 / 20)
            painter.drawRect(QRectF(left, horizon - tall, wide + 1, tall + 2))
            left += wide
    painter.fillRect(QRectF(x, horizon, width, y + height - horizon), QColor("#2C2149"))
    rail = QColor("#241B3F")
    top = y + height * 0.5
    painter.setPen(QPen(rail, 1.4))
    mesh = height * 0.045
    span = horizon - top
    steps = int((width + span) / mesh) + 1
    for index in range(steps):
        start = x + index * mesh
        painter.drawLine(QPointF(start, top), QPointF(start - span, horizon))
        painter.drawLine(QPointF(start - span, top), QPointF(start, horizon))
    painter.setPen(QPen(rail, max(4.0, height * 0.011)))
    painter.drawLine(QPointF(x, top), QPointF(x + width, top))
    painter.drawLine(QPointF(x, horizon), QPointF(x + width, horizon))
    for index in range(7):
        post = x + width * (0.03 + index * 0.157)
        painter.drawLine(QPointF(post, top - height * 0.02), QPointF(post, horizon))
