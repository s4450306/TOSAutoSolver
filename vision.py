"""珠子辨識:使用者學習樣本優先,否則用 HSV 色相 + 中央圖案形狀。"""
import logging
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


# 中央圖案在 64x64 格內的範圍(避開右上角的附加圖示);比對時容許 ±4 像素位移
_PY, _PX, _SHIFT = (16, 50), (15, 47), 4


def _symbol(img):
    """取三色最小值:白色/淺色圖案會變亮,底色不論哪一色都偏暗。"""
    return img.min(axis=2)


def _patch(img):
    return _symbol(img)[_PY[0]:_PY[1], _PX[0]:_PX[1]]


def _window(img):
    return _symbol(img)[_PY[0] - _SHIFT:_PY[1] + _SHIFT, _PX[0] - _SHIFT:_PX[1] + _SHIFT]


def _ncc(window, patch):
    score = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
    return float(np.nan_to_num(score, posinf=0.0, neginf=0.0).max())


class ShapeStore:
    """每個屬性最多保存幾張「中央圖案」樣本,由辨識結果自動累積。"""

    PER_ELEMENT = 3
    MIN_CONTRAST = 8.0  # 中央一片單色代表沒有圖案可比

    def __init__(self, folder):
        self.folder = folder
        self.items = []  # (路徑, 圖案, 屬性)
        if not os.path.isdir(folder):
            return
        for fn in sorted(os.listdir(folder)):
            name = fn.split("_")[0]
            if name not in ELEMENTS or not fn.endswith(".png"):
                continue
            path = os.path.join(folder, fn)
            try:
                img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
            except OSError:
                continue
            if img is not None and img.shape == (_PY[1] - _PY[0], _PX[1] - _PX[0]):
                self.items.append((path, img, ELEMENTS.index(name)))

    def match(self, img):
        """回傳 (屬性, 相似度, 與第二名屬性的差距) 或 None。"""
        window = _window(img)
        if not self.items or window.std() < self.MIN_CONTRAST:
            return None
        best = {}
        for _, patch, elem in self.items:
            best[elem] = max(best.get(elem, 0.0), _ncc(window, patch))
        ranked = sorted(((s, e) for e, s in best.items()), reverse=True)
        second = ranked[1][0] if len(ranked) > 1 else 0.0
        return ranked[0][1], ranked[0][0], ranked[0][0] - second

    def add(self, img, element, confirmed=False):
        """加入樣本。confirmed 表示使用者確認過,會移除與之矛盾的舊樣本。"""
        patch = _patch(img)
        if element >= len(ELEMENTS) or patch.std() < self.MIN_CONTRAST:
            return
        window = _window(img)
        similar = [(item, _ncc(window, item[1])) for item in self.items]
        if confirmed:
            for item, score in similar:
                if item[2] != element and score > 0.85:
                    self._remove(item)
        elif any(item[2] != element and score > 0.85 for item, score in similar):
            return
        if any(item[2] == element and score > 0.97 for item, score in similar):
            return
        same = [i for i in self.items if i[2] == element]
        if len(same) >= self.PER_ELEMENT:
            if not confirmed:
                return
            self._remove(same[0])
        try:
            os.makedirs(self.folder, exist_ok=True)
            path = os.path.join(self.folder, f"{ELEMENTS[element]}_{time.time_ns()}.png")
            save_image(path, patch)
        except OSError:
            logging.exception("圖案樣本寫入失敗")
            return
        self.items.append((path, patch.copy(), element))

    def _remove(self, item):
        try:
            os.remove(item[0])
        except OSError:
            pass
        self.items = [i for i in self.items if i[0] != item[0]]

    def clear(self):
        for item in list(self.items):
            self._remove(item)


def apply_shape(cell, found, cfg):
    """用圖案比對結果修正顏色判斷。"""
    if not found:
        return
    elem, score, margin = found
    if score < cfg["shape_accept"] or margin < cfg["shape_margin"]:
        return
    threshold = cfg["confidence_threshold"]
    if cell.confidence >= threshold:
        if elem != cell.element and score >= cfg["shape_override"]:
            cell.confidence = 0.3   # 顏色和圖案明顯矛盾 → 請使用者確認
    elif elem == cell.element or score >= cfg["shape_override"]:
        cell.element, cell.confidence = elem, max(score, threshold)


class TemplateStore:
    """學習樣本。檔名格式:屬性_旗標_時間.png(旗標 e/q/f/w/z,n 表示無)。"""

    def __init__(self, folder):
        self.folder = folder
        self.items = []  # (路徑, 影像, 屬性, 旗標字串)
        self.load()
        self.shapes = ShapeStore(os.path.join(folder, "shapes"))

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
            self.shapes.add(img, cell.element, confirmed=True)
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
        self.shapes.clear()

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
    cells, by_color = [], []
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
            by_color.append((img, cells[-1]))
    # 先用顏色很確定的格子累積圖案樣本,再回頭檢查每一格
    for img, cell in by_color:
        if cell.confidence >= 0.8:
            store.shapes.add(img, cell.element)
    for img, cell in by_color:
        apply_shape(cell, store.shapes.match(img), cfg)
    return cells, images
