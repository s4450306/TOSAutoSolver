"""滑鼠拖曳(Win32 SendInput)與全域急停熱鍵。"""
import ctypes
import sys
import threading
import time
from ctypes import wintypes

from board import COLS, ROWS

IS_WINDOWS = sys.platform == "win32"
_MOVE, _LDOWN, _LUP, _VIRTUALDESK, _ABSOLUTE = 0x0001, 0x0002, 0x0004, 0x4000, 0x8000


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("mi", _MOUSEINPUT)]


class Win32Mouse:
    def __init__(self):
        self.u = ctypes.WinDLL("user32", use_last_error=True)

    def _send(self, flags, dx=0, dy=0):
        inp = _INPUT(0, _MOUSEINPUT(dx, dy, 0, flags, 0, 0))
        if self.u.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp)) != 1:
            raise OSError("SendInput 失敗,滑鼠操作被系統拒絕")

    def move(self, x, y):
        # 76~79:虛擬桌面(多螢幕)的左、上、寬、高
        vx, vy, vw, vh = (self.u.GetSystemMetrics(i) for i in (76, 77, 78, 79))
        self._send(_MOVE | _ABSOLUTE | _VIRTUALDESK,
                   round((x - vx) * 65535 / max(vw - 1, 1)),
                   round((y - vy) * 65535 / max(vh - 1, 1)))

    def down(self):
        self._send(_LDOWN)

    def up(self):
        self._send(_LUP)


class SafeDragger:
    """所有按下/放開都經過同一把鎖,確保急停後不會再按下。"""

    def __init__(self, mouse, stop_event: threading.Event):
        self.mouse = mouse
        self.stop_event = stop_event
        self.lock = threading.Lock()
        self.pressed = False

    def press(self):
        with self.lock:
            if self.stop_event.is_set():
                return False
            self.mouse.down()
            self.pressed = True
            return True

    def release(self):
        with self.lock:
            if self.pressed:
                self.pressed = False
                self.mouse.up()

    def emergency_stop(self):
        self.stop_event.set()
        self.release()

    def drag_path(self, points, cfg):
        """沿著 points(螢幕座標)拖曳。完成回傳 True,被急停回傳 False。"""
        wait = self.stop_event.wait
        substeps = max(1, int(cfg["move_substeps"]))
        step_s = cfg["cell_move_ms"] / 1000 / substeps
        winmm = ctypes.windll.winmm if IS_WINDOWS else None
        if winmm:
            winmm.timeBeginPeriod(1)  # 提高計時精度
        try:
            if self.stop_event.is_set():
                return False
            self.mouse.move(*points[0])
            if wait(0.05) or not self.press():
                return False
            if wait(cfg["hold_before_ms"] / 1000):
                return False
            deadline = time.perf_counter() + cfg["drag_time_limit_s"]
            for (x0, y0), (x1, y1) in zip(points, points[1:]):
                for i in range(1, substeps + 1):
                    if self.stop_event.is_set():
                        return False
                    if time.perf_counter() > deadline:
                        raise TimeoutError("超過拖曳時間上限,已放開滑鼠。請調快速度或減少步數。")
                    self.mouse.move(x0 + (x1 - x0) * i / substeps, y0 + (y1 - y0) * i / substeps)
                    if wait(step_s):
                        return False
                if wait(cfg["cell_pause_ms"] / 1000):
                    return False
            return not wait(cfg["hold_after_ms"] / 1000)
        finally:
            self.release()
            if winmm:
                winmm.timeEndPeriod(1)


class HotkeyWatcher(threading.Thread):
    """獨立執行緒輪詢急停鍵,不受 GUI 忙碌影響。"""

    def __init__(self, vk, callback):
        super().__init__(daemon=True)
        self.vk, self.callback = int(vk), callback

    def run(self):
        if not IS_WINDOWS:
            return
        u = ctypes.WinDLL("user32")
        was_down = False
        while True:
            down = bool(u.GetAsyncKeyState(self.vk) & 0x8000)
            if down and not was_down:
                self.callback()
            was_down = down
            time.sleep(0.01)


def path_points(path, board_xywh):
    """格子索引路徑 → 各格中心的螢幕座標。"""
    x, y, w, h = board_xywh
    cw, ch = w / COLS, h / ROWS
    return [(x + (i % COLS + 0.5) * cw, y + (i // COLS + 0.5) * ch) for i in path]


def max_steps_within_time(cfg):
    """依速度設定推算時間上限內最多可走幾步(保留 15% 餘裕)。"""
    per_step = (cfg["cell_move_ms"] + cfg["cell_pause_ms"]) / 1000
    usable = cfg["drag_time_limit_s"] * 0.85
    return max(1, min(int(cfg["max_steps"]), int(usable / max(per_step, 0.001))))
