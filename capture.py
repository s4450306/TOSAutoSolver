"""Windows 視窗定位與截圖。"""
import ctypes
import os
import sys
import time
from ctypes import wintypes

import mss
import numpy as np

IS_WINDOWS = sys.platform == "win32"
LD_CLASS = "LDPlayerMainFrame"

if IS_WINDOWS:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    _ENUM = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [_ENUM, wintypes.LPARAM]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    for _name in ("IsWindowVisible", "IsIconic", "SetForegroundWindow"):
        getattr(user32, _name).argtypes = [wintypes.HWND]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.WindowFromPoint.argtypes = [wintypes.POINT]
    user32.WindowFromPoint.restype = wintypes.HWND


class CaptureError(Exception):
    """可直接顯示給使用者的錯誤。"""


def set_dpi_aware():
    """讓座標等於實際像素(必須在建立視窗前呼叫)。"""
    if not IS_WINDOWS:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        user32.SetProcessDPIAware()


def find_window(keywords):
    if not IS_WINDOWS:
        raise CaptureError("視窗定位僅支援 Windows。")
    found = []

    def callback(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == os.getpid():
            return True
        title, cls = ctypes.create_unicode_buffer(256), ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, title, 256)
        user32.GetClassNameW(hwnd, cls, 256)
        text = title.value
        if any(k.lower() in text.lower() for k in keywords):
            # 排序:雷電主視窗類別 > 標題完全相符 > 部分相符
            rank = 0 if cls.value == LD_CLASS else (1 if text in keywords else 2)
            found.append((rank, hwnd))
        return True

    user32.EnumWindows(_ENUM(callback), 0)
    if not found:
        raise CaptureError("找不到雷電模擬器視窗。\n請確認模擬器已開啟,"
                           "或在 config.json 的 window_titles 加入視窗標題。")
    return min(found, key=lambda x: x[0])[1]


def client_rect(hwnd):
    """回傳視窗內容區的螢幕座標 (x, y, w, h)。"""
    rect, pt = wintypes.RECT(), wintypes.POINT(0, 0)
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)) or \
            not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        raise CaptureError("無法取得模擬器視窗位置,視窗可能已關閉。")
    if rect.right < 100 or rect.bottom < 100:
        raise CaptureError("模擬器視窗太小或已最小化。")
    return pt.x, pt.y, rect.right, rect.bottom


def focus_window(hwnd):
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.3)


def _pid(hwnd):
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def is_foreground(hwnd):
    return _pid(user32.GetForegroundWindow()) == _pid(hwnd)


def is_on_window(hwnd, x, y):
    """確認螢幕座標 (x, y) 最上層的視窗就是模擬器(沒有被遮住)。"""
    top = user32.WindowFromPoint(wintypes.POINT(int(x), int(y)))
    return _pid(top) == _pid(hwnd)


def grab(x, y, w, h):
    """截取螢幕區域,回傳 BGR 影像。"""
    try:
        with mss.mss() as sct:
            shot = sct.grab({"left": x, "top": y, "width": w, "height": h})
    except mss.exception.ScreenShotError as e:
        raise CaptureError(f"截圖失敗:{e}") from e
    return np.asarray(shot)[:, :, :3].copy()


def grab_client(keywords):
    """回傳 (hwnd, 內容區矩形, 影像)。"""
    hwnd = find_window(keywords)
    focus_window(hwnd)
    rect = client_rect(hwnd)
    return hwnd, rect, grab(*rect)


def board_rect(rect, roi):
    """比例 ROI → 螢幕像素矩形。"""
    x, y, w, h = rect
    rx, ry, rw, rh = roi
    return x + round(rx * w), y + round(ry * h), round(rw * w), round(rh * h)
