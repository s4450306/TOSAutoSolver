"""盾牌設定的儲存 / 讀取(presets.json,與 EXE 同資料夾)。"""
import json
import logging
import os

import config

PATH = os.path.join(config.app_dir(), "presets.json")
SLOTS = 20


def load_all() -> list:
    """回傳長度固定為 SLOTS 的清單,空位為 None。壞檔會先改名備份。"""
    slots = [None] * SLOTS
    if not os.path.exists(PATH):
        return slots
    try:
        with open(PATH, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        for i, item in enumerate(data[:SLOTS]):
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                slots[i] = item
    except (OSError, ValueError, TypeError, KeyError):
        logging.exception("presets.json 讀取失敗")
        try:
            os.replace(PATH, PATH + ".bad")
        except OSError:
            pass
    return slots


def save_all(slots: list) -> None:
    """失敗時拋出 OSError。"""
    tmp = PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(slots, f, ensure_ascii=False, indent=2)
    os.replace(tmp, PATH)
