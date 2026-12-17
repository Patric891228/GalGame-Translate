"""測試用的假遊戲：有人名欄、逐字顯示的對白、按鈕與會動的背景。點一下換下一句。"""

import sys

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QApplication, QWidget

LINES = [
    ("美咲", "「明日の放課後、駅前で待ってるね。」"),
    ("", "彼女はそう言って、夕焼けの教室を出ていった。"),
    ("春人", "「やっぱり、今日は一緒に帰ろうか？」"),
    ("美咲", "「うん。どこに寄っていく？」"),
]
CHOICES = ["駅前の喫茶店に行く", "本屋に寄る", "まっすぐ家に帰る"]  # 最後一句會出現選項


class Game(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("テストゲーム")
        self.setFixedSize(960, 540)
        self.index = self.shown = self.tick = 0
        timer = QTimer(self)
        timer.timeout.connect(self.step)
        timer.start(50)

    def step(self):
        self.tick += 1
        self.shown += 1
        self.update()

    def mousePressEvent(self, _):
        self.index, self.shown = (self.index + 1) % len(LINES), 0

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#5577aa"))
        painter.fillRect(self.tick * 4 % 960, 100, 60, 60, QColor("#ffccdd"))
        painter.fillRect(0, 370, 960, 170, QColor(16, 16, 32))
        painter.setPen(QColor("white"))
        name, text = LINES[self.index]
        if self.index == len(LINES) - 1 and self.shown > len(text) + 10:
            font = QFont("Yu Gothic UI")
            font.setPixelSize(24)
            painter.setFont(font)
            for i, choice in enumerate(CHOICES):
                box = QRect(280, 90 + i * 80, 400, 50)
                painter.fillRect(box, QColor(16, 16, 32, 220))
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, choice)
        for size, area, content in (
            (22, QRect(80, 380, 300, 34), name),
            (28, QRect(80, 420, 700, 90), text[:self.shown]),
            (14, QRect(840, 420, 110, 20), "クイックセーブ"),
            (14, QRect(840, 450, 110, 20), "オート"),
        ):
            font = QFont("Yu Gothic UI")
            font.setPixelSize(size)
            painter.setFont(font)
            painter.drawText(area, Qt.TextFlag.TextWordWrap, content)


app = QApplication(sys.argv)
game = Game()
game.move(30, 30)
game.show()
app.exec()
