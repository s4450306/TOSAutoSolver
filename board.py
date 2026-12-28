"""盤面資料模型(vision / solver / gui 共用)。"""
from dataclasses import dataclass

ROWS, COLS = 5, 6
CELLS = ROWS * COLS

ELEMENTS = ["water", "fire", "wood", "light", "dark", "heart"]
ELEMENT_NAMES = ["水", "火", "木", "光", "暗", "心"]
UNKNOWN = 6  # 未知屬性(永遠不參與消除)


@dataclass
class Cell:
    element: int = UNKNOWN
    enhanced: bool = False   # 強化珠
    question: bool = False   # 問號珠
    frozen: bool = False     # 冰凍珠:不可交換
    weathered: bool = False  # 風化珠:路徑不可經過
    electric: bool = False   # 電擊珠:必須首消(狀態跟著珠子移動)
    keep: bool = False       # 使用者指定保留:不可首消(跟著珠子移動)
    puzzle: bool = False     # 拼圖盾格(盤面固定位置)
    confidence: float = 0.0
    confirmed: bool = False  # 使用者已手動確認
    edited: bool = False     # 使用者改過,可作為學習樣本

    def needs_fix(self, threshold: float) -> bool:
        return not self.confirmed and self.confidence < threshold
