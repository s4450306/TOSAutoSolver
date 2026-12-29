"""設定檔讀寫。打包成 EXE 後,設定一律存在 EXE 所在資料夾。"""
import copy
import json
import logging
import os
import sys


def app_dir() -> str:
    """回傳可寫入資料的資料夾(不是 PyInstaller 的暫存 _MEIPASS)。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


CONFIG_PATH = os.path.join(app_dir(), "config.json")
TEMPLATE_DIR = os.path.join(app_dir(), "templates")
CAPTURE_DIR = os.path.join(app_dir(), "captures")
LOG_PATH = os.path.join(app_dir(), "tos_solver.log")

DEFAULTS = {
    # 模擬器視窗標題關鍵字(任一符合即可)
    "window_titles": ["雷電模擬器", "雷电模拟器", "LDPlayer"],
    # 盤面位置:相對於模擬器視窗內容區的比例 [x, y, w, h];None 代表尚未校準
    "board_roi": None,
    # 隊伍欄角色圖示的高度(相對視窗內容區);使用角色珠前需校準
    "team_row_ratio": None,
    # --- 辨識 ---
    "confidence_threshold": 0.60,
    "template_accept": 0.82,
    "shape_accept": 0.55,      # 中央圖案比對:最低相似度
    "shape_margin": 0.15,      # 與第二名屬性的最小差距
    "shape_override": 0.80,    # 顏色不確定時,圖案需多像才能推翻顏色
    "flag_accept": 0.93,       # 套用強化/冰凍等狀態所需的相似度
    # OpenCV 色相範圍 (0-179),可依實機畫面微調
    "hue_ranges": {
        "fire": [[0, 12], [174, 179]],
        "light": [[15, 35]],
        "wood": [[38, 85]],
        "water": [[88, 125]],
        "dark": [[126, 154]],
        "heart": [[155, 173]],
    },
    # --- 搜尋 ---
    "beam_width": 1500,
    "step_cap": 200,            # 路徑步數的絕對上限(實際由轉珠秒數決定)
    "search_time_limit": 6.0,
    # --- 滑動控制 ---
    "cell_move_ms": 55,         # 移動一格所需時間
    "diagonal_move_ms": 75,     # 斜轉一格所需時間(介面可調;距離約為直步 1.4 倍)
    "cell_pause_ms": 8,         # 每格中心停留時間
    "move_substeps": 6,         # 每格插值點數
    "hold_before_ms": 120,      # 按下後停頓(確保遊戲抓起珠子)
    "hold_after_ms": 60,        # 放開前停頓
    "drag_time_limit_s": 4.5,   # 轉珠秒數(介面可調),路徑長度依此計算
    "stop_hotkey_vk": 123,      # 123 = F12
    # 轉珠前重新截圖比對:單格平均色差門檻 / 允許超標格數
    "verify_cell_diff": 30,
    "verify_max_changed": 3,
}


def load_config() -> dict:
    """讀取設定;缺少的欄位用預設值補齊,壞檔則備份後重建。"""
    cfg = copy.deepcopy(DEFAULTS)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("config.json 不是物件")
            for key, value in data.items():
                default = DEFAULTS.get(key)
                # 數值欄位型別錯誤時忽略,沿用預設
                if isinstance(default, (int, float)) and not isinstance(value, (int, float)):
                    continue
                cfg[key] = value
        except (OSError, ValueError):
            logging.exception("config.json 讀取失敗")
            try:
                os.replace(CONFIG_PATH, CONFIG_PATH + ".bad")
            except OSError:
                pass
    roi = cfg["board_roi"]
    if roi is not None and not (isinstance(roi, list) and len(roi) == 4
                                and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in roi)):
        cfg["board_roi"] = None  # 座標格式錯誤 → 視為未校準
    ratio = cfg["team_row_ratio"]
    if ratio is not None and not (isinstance(ratio, (int, float)) and 0 <= ratio <= 1):
        cfg["team_row_ratio"] = None
    return cfg


def save_config(cfg: dict) -> None:
    """先寫暫存檔再取代,避免中途中斷造成壞檔。失敗時拋出 OSError。"""
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CONFIG_PATH)
