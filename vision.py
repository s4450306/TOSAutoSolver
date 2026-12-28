"""珠子辨識:使用者學習樣本優先,否則用 HSV 色相規則。"""
import os
import time

import cv2
import numpy as np

from board import COLS, ELEMENTS, ROWS, UNKNOWN, Cell

SIZE = 64  # 單格正規化邊長


def split_cells(board_img):
    """把盤面 BGR 影像切成 30 個 SIZE x SIZE 的格子。"""
    resized = cv2.resize(board_img, (COLS * SIZE, ROWS * SIZE), interpolation=cv2.INTER_AREA)
    return [resized[r * SIZE:(r + 1) * SIZE, c * SIZE:(c + 1) * SIZE].copy()
            for r in range(ROWS) for c in range(COLS)]


def _circle_mask(ratio):
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(mask, (SIZE // 2, SIZE // 2), int(SIZE * ratio), 255, -1)
    return mask


CENTER = _circle_mask(0.36)


def classify_by_hue(cell_img, hue_ranges):
    """回傳 (屬性索引, 信心度 0~1)。"""
    hsv = cv2.cvtColor(cell_img, cv2.COLOR_BGR2HSV)
    pix = hsv[CENTER > 0]
    colored = pix[(pix[:, 1] > 70) & (pix[:, 2] > 60)]
    if len(colored) == 0:
        return UNKNOWN, 0.0
    hist = np.bincount(colored[:, 0], minlength=180)
    votes = [sum(int(hist[lo:hi + 1].sum()) for lo, hi in hue_ranges.get(name, []))
             for name in ELEMENTS]
    best = int(np.argmax(votes))
    if votes[best] == 0:
        return UNKNOWN, 0.0
    purity = votes[best] / len(colored)          # 主色占有色像素比例
    coverage = min(1.0, len(colored) / len(pix) / 0.5)  # 有色像素是否足夠
    return best, float(purity * coverage)


def _histogram(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], CENTER, [30, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def similarity(a, b):
    """顏色直方圖 + 灰階範本比對(容許數像素位移)。"""
    color = cv2.compareHist(_histogram(a), _histogram(b), cv2.HISTCMP_CORREL)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(ga, gb[6:-6, 6:-6], cv2.TM_CCOEFF_NORMED)
    shape = float(np.nan_to_num(res, posinf=0.0, neginf=0.0).max())
    return max(0.0, min(1.0, 0.5 * float(color) + 0.5 * shape))


def save_image(path, img):
    """存成 PNG(支援中文路徑)。失敗時拋出 OSError。"""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise OSError("圖片編碼失敗")
    buf.tofile(path)


def read_board_image(path, roi=None):
    """讀取盤面圖片。整張模擬器截圖會依校準比例 roi 裁切;無法使用時拋出 ValueError。"""
    try:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error) as e:
        raise ValueError(f"無法讀取圖片:{e}") from e
    if img is None:
        raise ValueError("這個檔案不是可讀取的圖片。")

    def looks_like_board(a):
        h, w = a.shape[:2]
        return w >= 120 and h >= 100 and 0.9 < (w / COLS) / (h / ROWS) < 1.1

    if looks_like_board(img):
        return img
    if roi:
        h, w = img.shape[:2]
        x, y, rw, rh = roi
        x, y = round(x * w), round(y * h)
        cut = img[y:y + round(rh * h), x:x + round(rw * w)]
        if looks_like_board(cut):
            return cut
    raise ValueError("圖片不是 6×5 盤面,也無法依校準位置裁切。\n"
                     "請使用「儲存畫面圖片」存的檔案,或完整的模擬器截圖。")


def changed_cells(a, b, threshold):
    """回傳兩張盤面中畫面不同的格子索引。"""
    return [i for i, (x, y) in enumerate(zip(split_cells(a), split_cells(b)))
            if float(np.mean(cv2.absdiff(x, y)[12:-12, 12:-12])) > threshold]


class TemplateStore:
    """學習樣本。檔名格式:屬性_旗標_時間.png(旗標 e/q/f/w/z,n 表示無)。"""

    def __init__(self, folder):
        self.folder = folder
        self.items = []  # (路徑, 影像, 屬性, 旗標字串)
        self.load()

    def load(self):
        self.items = []
        if not os.path.isdir(self.folder):
            return
        names = ELEMENTS + ["unknown"]
        for fn in os.listdir(self.folder):
            parts = fn[:-4].split("_")
            if not fn.endswith(".png") or len(parts) != 3 or parts[0] not in names:
                continue
            path = os.path.join(self.folder, fn)
            try:  # 用 fromfile/imdecode 支援中文路徑
                img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            except OSError:
                continue
            if img is not None and img.shape[:2] == (SIZE, SIZE):
                self.items.append((path, img, names.index(parts[0]), parts[1]))

    def add(self, img, cell: Cell):
        os.makedirs(self.folder, exist_ok=True)
        flags = "".join(k for k, on in (("e", cell.enhanced), ("q", cell.question),
                                        ("f", cell.frozen), ("w", cell.weathered),
                                        ("z", cell.electric)) if on) or "n"
        # 移除幾乎相同的舊樣本,避免互相矛盾
        for item in list(self.items):
            if similarity(img, item[1]) > 0.985:
                self._remove(item)
        name = (ELEMENTS + ["unknown"])[cell.element]
        path = os.path.join(self.folder, f"{name}_{flags}_{time.time_ns()}.png")
        ok, buf = cv2.imencode(".png", img)
        if ok:
            buf.tofile(path)
            self.items.append((path, img.copy(), cell.element, flags))

    def learn(self, images, cells, threshold):
        """保存使用者改過的格子;有特殊狀態時,另存同屬普通珠作為對照。"""
        for img, cell in zip(images, cells):
            if not cell.edited or cell.needs_fix(threshold):
                continue
            self.add(img, cell)
            cell.edited = False
            if not (cell.enhanced or cell.question or cell.frozen or cell.weathered
                    or cell.electric):
                continue
            for other_img, other in zip(images, cells):
                if (other.element == cell.element and not other.needs_fix(threshold)
                        and not (other.enhanced or other.question or other.frozen
                                 or other.weathered or other.electric)):
                    self.add(other_img, other)
                    break

    def _remove(self, item):
        try:
            os.remove(item[0])
        except OSError:
            pass
        self.items = [i for i in self.items if i[0] != item[0]]

    def clear(self):
        for item in list(self.items):
            self._remove(item)

    def match(self, img):
        """回傳 (分數, 屬性, 旗標, 與次佳不同標籤的差距) 或 None。"""
        if not self.items:
            return None
        scored = sorted(((similarity(img, t), e, f) for _, t, e, f in self.items), reverse=True)
        score, elem, flags = scored[0]
        other = next((s for s, e, f in scored[1:] if (e, f) != (elem, flags)), 0.0)
        return score, elem, flags, score - other


def recognize(board_img, cfg, store: TemplateStore):
    """辨識整個盤面,回傳 (cells, 30 格影像)。"""
    images = split_cells(board_img)
    cells = []
    for img in images:
        found = store.match(img)
        if found and found[0] >= cfg["template_accept"]:
            score, elem, flags, margin = found
            conf = score if margin >= 0.01 else 0.3  # 兩種標籤太像 → 要求確認
            if flags != "n" and score < cfg["flag_accept"]:
                conf = 0.3  # 特殊狀態不夠像 → 要求確認
            cells.append(Cell(element=elem, confidence=float(conf),
                              enhanced="e" in flags, question="q" in flags,
                              frozen="f" in flags, weathered="w" in flags,
                              electric="z" in flags))
        else:
            elem, conf = classify_by_hue(img, cfg["hue_ranges"])
            cells.append(Cell(element=elem, confidence=conf))
    return cells, images
