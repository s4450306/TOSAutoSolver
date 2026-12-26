"""首消判定 + Beam Search 路徑搜尋。

盤面以位元遮罩表示:第 r 列第 c 欄對應 bit (r*6+c)。
只計算「首消」,不模擬天降。
"""
import time
from dataclasses import dataclass, field

from board import CELLS, COLS, ELEMENT_NAMES, ROWS

FULL = (1 << CELLS) - 1
_COL0 = sum(1 << (r * COLS) for r in range(ROWS))
_NOT_FIRST = FULL & ~_COL0
_NOT_LAST = FULL & ~(_COL0 << (COLS - 1))
_H_START = sum(1 << (r * COLS + c) for r in range(ROWS) for c in range(COLS - 2))
ENH = 7  # masks[0..5]=六屬性, masks[6]=未知, masks[7]=強化


def bit(r, c):
    return 1 << (r * COLS + c)


def popcount(x):
    return x.bit_count()


def _build_shapes():
    row = [sum(bit(r, c) for c in range(COLS)) for r in range(ROWS)]
    line5 = [sum(bit(r, c + i) for i in range(5)) for r in range(ROWS) for c in range(COLS - 4)]
    line5 += [sum(bit(r + i, c) for i in range(5)) for r in range(ROWS - 4) for c in range(COLS)]
    cross = [bit(r, c) | bit(r - 1, c) | bit(r + 1, c) | bit(r, c - 1) | bit(r, c + 1)
             for r in range(1, ROWS - 1) for c in range(1, COLS - 1)]
    return {"row": row, "line5": line5, "cross": cross}


SHAPES = _build_shapes()
SHAPE_NAMES = {"row": "橫排", "line5": "五連珠", "cross": "十字"}


def _lines_through():
    """每一格所屬的所有 3 連直線遮罩(供啟發式評分用)。"""
    lines = [sum(bit(r, c + i) for i in range(3)) for r in range(ROWS) for c in range(COLS - 2)]
    lines += [sum(bit(r + i, c) for i in range(3)) for r in range(ROWS - 2) for c in range(COLS)]
    return [[m for m in lines if m >> i & 1] for i in range(CELLS)]


LINES = _lines_through()


def alignment(masks, targets):
    """目標格平均有多接近「被 3 連消除」(0~1)。"""
    total, n = 0.0, 0
    for i in range(CELLS):
        if targets >> i & 1:
            n += 1
            for elem in range(6):
                if masks[elem] >> i & 1:
                    total += max(popcount(line & masks[elem]) for line in LINES[i]) / 3
                    break
    return total / max(n, 1)


def find_groups(masks):
    """回傳首消的 Combo 清單 [(屬性, 遮罩), ...]。

    規則:橫/直 3 顆以上消除;同色且相鄰的消除珠合併為 1 Combo。
    """
    groups = []
    for elem in range(6):
        m = masks[elem]
        h = m & (m >> 1) & (m >> 2) & _H_START
        v = m & (m >> COLS) & (m >> (2 * COLS))
        if not (h or v):
            continue
        matched = h | (h << 1) | (h << 2) | v | (v << COLS) | (v << (2 * COLS))
        while matched:
            group = matched & -matched
            while True:
                grown = (group | ((group & _NOT_LAST) << 1) | ((group & _NOT_FIRST) >> 1)
                         | (group << COLS) | (group >> COLS)) & matched
                if grown == group:
                    break
                group = grown
            groups.append((elem, group))
            matched &= ~group
    return groups


@dataclass
class Goals:
    """盾牌條件。"""
    combo_mode: str = "max"                   # "max" 或 "exact"
    combo_exact: int = 5
    require_elements: set = field(default_factory=set)   # 首消兼:需消到
    clear_elements: set = field(default_factory=set)     # 首消清光:剩 0
    enhanced_elements: set = field(default_factory=set)  # 需消到該屬性強化珠
    enhanced_five: bool = False               # 五色強化
    shape: str = ""                           # "", "row", "line5", "cross"
    shape_element: int = -1                   # -1 = 任意
    puzzle: bool = False
    puzzle_same_element: bool = False
    puzzle_single_group: bool = False
    avoid_interference: bool = True


class Evaluator:
    def __init__(self, cells, goals: Goals):
        self.goals = goals
        masks = [0] * 8
        for i, c in enumerate(cells):
            masks[c.element] |= 1 << i
            if c.enhanced:
                masks[ENH] |= 1 << i
        self.start_masks = tuple(masks)
        self.puzzle_mask = sum(1 << i for i, c in enumerate(cells) if c.puzzle)
        self.blocked = 0
        if goals.avoid_interference:
            self.blocked = sum(1 << i for i, c in enumerate(cells) if c.frozen or c.weathered)

    def warnings(self):
        """找出「理論上不可能達成」的條件,事先提醒。"""
        g, m, out = self.goals, self.start_masks, []
        for e in sorted(g.require_elements | g.clear_elements):
            n = popcount(m[e])
            if n < 3 and (e in g.require_elements or n > 0):
                out.append(f"{ELEMENT_NAMES[e]}珠只有 {n} 顆,無法達成消除條件")
        enh = set(g.enhanced_elements) | (set(range(5)) if g.enhanced_five else set())
        for e in sorted(enh):
            if not m[e] & m[ENH]:
                out.append(f"盤面沒有{ELEMENT_NAMES[e]}強化珠")
        if g.shape:
            size = popcount(SHAPES[g.shape][0])
            elems = range(6) if g.shape_element < 0 else [g.shape_element]
            if all(popcount(m[e]) < size for e in elems):
                out.append(f"珠數不足,無法排出{SHAPE_NAMES[g.shape]}")
        if g.puzzle and not self.puzzle_mask:
            out.append("已勾選拼圖盾,但尚未標記任何拼圖格")
        return out

    def evaluate(self, masks, detail=False):
        """回傳 (分數, combos, 盾牌狀態清單)。detail=False 時狀態清單為空。"""
        g = self.goals
        groups = find_groups(masks)
        combos = len(groups)
        cleared, by_elem = 0, [0] * 6
        for elem, mask in groups:
            cleared |= mask
            by_elem[elem] |= mask

        passed, progress, status = 0, 0.0, []

        def check(name, ok, partial):
            nonlocal passed, progress
            passed += bool(ok)
            progress += 1.0 if ok else min(partial, 0.99)
            if detail:
                status.append((name, bool(ok)))

        if g.combo_mode == "exact":
            diff = abs(combos - g.combo_exact)
            check(f"首消剛好 {g.combo_exact} C", diff == 0, 1 - diff / 10)
        for e in sorted(g.require_elements):
            check(f"首消含{ELEMENT_NAMES[e]}", by_elem[e] != 0, 0)
        for e in sorted(g.clear_elements):
            total = popcount(masks[e])
            left = popcount(masks[e] & ~cleared)
            check(f"首消全{ELEMENT_NAMES[e]}", left == 0, (total - left) / max(total, 1))
        for e in sorted(g.enhanced_elements):
            check(f"{ELEMENT_NAMES[e]}強化", by_elem[e] & masks[ENH] != 0, 0)
        if g.enhanced_five:
            got = sum(1 for e in range(5) if by_elem[e] & masks[ENH])
            check("五色強化", got == 5, got / 5)
        if g.shape:
            elems = range(6) if g.shape_element < 0 else [g.shape_element]
            patterns = SHAPES[g.shape]
            ok = any(p & grp == p for el, grp in groups if el in elems for p in patterns)
            partial = 0.0
            if not ok:
                size = popcount(patterns[0])
                partial = max(popcount(p & masks[e]) for e in elems for p in patterns) / size
            label = "任意" if g.shape_element < 0 else ELEMENT_NAMES[g.shape_element]
            check(f"{label}{SHAPE_NAMES[g.shape]}", ok, partial)
        if g.puzzle and self.puzzle_mask:
            pm = self.puzzle_mask
            size = popcount(pm)
            if g.puzzle_single_group:       # 同一組 Combo 必定同屬性
                ok = any(pm & grp == pm for _, grp in groups)
                best = max((popcount(pm & grp) for _, grp in groups), default=0)
            elif g.puzzle_same_element:
                ok = any(pm & m == pm for m in by_elem)
                best = max(popcount(pm & m) for m in by_elem)
            else:
                ok = pm & cleared == pm
                best = popcount(pm & cleared)
            same = 0
            if g.puzzle_same_element or g.puzzle_single_group:
                same = max(popcount(pm & masks[e]) for e in range(6))
            partial = 0.0 if ok else (best + same * 0.5 + alignment(masks, pm) * size) / (size * 2.5)
            check("拼圖盾", ok, partial)

        score = passed * 100000 + progress * 8000
        if g.combo_mode == "exact":
            score -= abs(combos - g.combo_exact) * 1000
        else:
            score += combos * 1000
        score += popcount(cleared) * 10
        return score, combos, status


@dataclass
class Solution:
    path: list          # 依序經過的格子索引(含起點)
    combos: int
    status: list        # [(盾牌名稱, 是否達成)]
    elapsed: float

    @property
    def steps(self):
        return len(self.path) - 1


def neighbors(i):
    r, c = divmod(i, COLS)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS:
            yield nr * COLS + nc


def swap(masks, a, b):
    """交換 a、b 兩格,回傳新的遮罩 tuple。"""
    pair = (1 << a) | (1 << b)
    return tuple([m ^ pair if ((m >> a) ^ (m >> b)) & 1 else m for m in masks])


def solve(cells, goals: Goals, beam_width=1500, max_steps=35, time_limit=6.0, stop_event=None):
    """Beam Search。回傳 Solution;被中止或無路可走時回傳 None。"""
    t0 = time.perf_counter()
    ev = Evaluator(cells, goals)
    free = [i for i in range(CELLS) if not ev.blocked >> i & 1]
    adj = {i: [j for j in neighbors(i) if not ev.blocked >> j & 1] for i in free}

    # 節點: (分數, masks, 目前位置, 前一位置, 路徑鏈結)
    beam = [(0, ev.start_masks, i, -1, (i, None)) for i in free]
    best = None  # (含步數懲罰的分數, 路徑鏈結, masks)
    cache = {}

    for depth in range(1, max_steps + 1):
        candidates = {}
        for n, (_, masks, pos, prev, chain) in enumerate(beam):
            if n % 32 == 0:
                if stop_event is not None and stop_event.is_set():
                    return None
                if best and time.perf_counter() - t0 > time_limit:
                    break
            for nxt in adj[pos]:
                if nxt == prev:      # 不走回頭路
                    continue
                new = swap(masks, pos, nxt)
                key = (new, nxt)
                if key in candidates:
                    continue
                score = cache.get(new)
                if score is None:
                    score = cache[new] = ev.evaluate(new)[0]
                link = (nxt, chain)
                candidates[key] = (score, new, nxt, pos, link)
                value = score - depth * 3   # 路徑長度懲罰
                if best is None or value > best[0]:
                    best = (value, link, new)
        if not candidates or (best and time.perf_counter() - t0 > time_limit):
            break
        beam = sorted(candidates.values(), key=lambda s: s[0], reverse=True)[:beam_width]
        if len(cache) > 400000:
            cache.clear()

    if best is None:
        return None
    path, link = [], best[1]
    while link:
        path.append(link[0])
        link = link[1]
    path.reverse()
    _, combos, status = ev.evaluate(best[2], detail=True)
    return Solution(path, combos, status, time.perf_counter() - t0)
