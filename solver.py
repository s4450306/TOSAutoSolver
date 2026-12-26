"""首消判定 + Beam Search 路徑搜尋。

盤面以位元遮罩表示:第 r 列第 c 欄對應 bit (r*6+c)。
只計算「首消」,不模擬天降。
"""
import time
from dataclasses import dataclass, field, replace

from board import CELLS, COLS, ELEMENT_NAMES, ROWS

FULL = (1 << CELLS) - 1
_COL0 = sum(1 << (r * COLS) for r in range(ROWS))
_NOT_FIRST = FULL & ~_COL0
_NOT_LAST = FULL & ~(_COL0 << (COLS - 1))
_H_START = sum(1 << (r * COLS + c) for r in range(ROWS) for c in range(COLS - 2))
ENH, ELEC = 7, 8  # masks[0..5]=六屬性, [6]=未知, [7]=強化, [8]=電擊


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


def _dilate(m):
    return m | ((m & _NOT_LAST) << 1) | ((m & _NOT_FIRST) >> 1) | (m << COLS) | (m >> COLS)


CROSSES = SHAPES["cross"]
# 可同時存在的兩個十字位置 (a, b, 是否相鄰);相鄰時兩者必須不同屬性,否則會併成 1 組
CROSS_PAIRS = [(a, b, bool(_dilate(p) & q))
               for a, p in enumerate(CROSSES) for b, q in enumerate(CROSSES)
               if a != b and not p & q]


def match_crosses(groups, wanted, exact):
    """十字盾:回傳 {條件序號: 組別序號},一組 Combo 只能抵一個十字。"""
    fits = [[k for k, (elem, grp) in enumerate(groups)
             if (want < 0 or elem == want)
             and any(grp == p if exact else p & grp == p for p in CROSSES)]
            for want in wanted]
    if len(wanted) == 2:
        for a in fits[0]:
            for b in fits[1]:
                if a != b:
                    return {0: a, 1: b}
    for slot, found in enumerate(fits):
        if found:
            return {slot: found[0]}
    return {}


def cross_progress(masks, wanted):
    """距離排出指定十字還有多遠(0~1),讓搜尋有方向可循。"""
    counts = []  # counts[條件][位置] = (顆數, 屬性)
    for want in wanted:
        elems = range(6) if want < 0 else (want,)
        counts.append([max((popcount(p & masks[e]), e) for e in elems) for p in CROSSES])
    if len(wanted) == 1:
        return max(n for n, _ in counts[0]) / 5
    best = 0
    for a, b, touching in CROSS_PAIRS:
        (n1, e1), (n2, e2) = counts[0][a], counts[1][b]
        total = n1 + n2 - (2 if touching and e1 == e2 else 0)
        if total > best:
            best = total
    return best / 10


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
    shape: str = ""                           # "", "row", "line5"
    shape_element: int = -1                   # -1 = 任意
    crosses: tuple = ()                       # 十字盾,最多 2 個屬性;-1 = 任意
    cross_exact: bool = False                 # 十字組須剛好 5 顆
    puzzle: bool = False
    puzzle_same_element: bool = False
    puzzle_single_group: bool = False
    avoid_interference: bool = True
    forbid_elements: set = field(default_factory=set)    # 不可首消的屬性
    start_cell: int = -1        # 起始盾:指定起點格,-1 = 不限
    end_cell: int = -1          # 起始盾:指定終點(放手)格,-1 = 不限
    count_op: str = ""          # 首消粒數盾:"", ">=", "==", "<="
    count_n: int = 0


COUNT_LABELS = {">=": "至少", "==": "剛好", "<=": "至多"}


def cell_name(i):
    return f"{i // COLS + 1}列{i % COLS + 1}欄"


class Evaluator:
    def __init__(self, cells, goals: Goals):
        self.goals = goals
        masks = [0] * 9
        for i, c in enumerate(cells):
            masks[c.element] |= 1 << i
            if c.enhanced:
                masks[ENH] |= 1 << i
            if c.electric:
                masks[ELEC] |= 1 << i
        self.start_masks = tuple(masks)
        self.puzzle_mask = sum(1 << i for i, c in enumerate(cells) if c.puzzle)
        self.blocked = 0
        if goals.avoid_interference:
            self.blocked = sum(1 << i for i, c in enumerate(cells) if c.frozen or c.weathered)

    def warnings(self):
        """找出「理論上不可能達成」的條件,事先提醒。"""
        g, m, out = self.goals, self.start_masks, []
        wanted = g.require_elements | g.clear_elements | g.enhanced_elements
        wanted |= set(range(5)) if g.enhanced_five else set()
        wanted |= {e for e in g.crosses if e >= 0}
        if g.shape and g.shape_element >= 0:
            wanted.add(g.shape_element)
        wanted |= {e for e in range(6) if m[ELEC] & m[e]}
        for e in sorted(wanted & g.forbid_elements):
            out.append(f"{ELEMENT_NAMES[e]}珠設為禁消,但其他條件(或電擊珠)需要消除它")
        if m[ELEC] & m[6]:
            out.append("有電擊珠屬性未知,無法消除")
        for e in range(6):
            if m[ELEC] & m[e] and popcount(m[e]) < 3:
                out.append(f"電擊{ELEMENT_NAMES[e]}珠無法消除({ELEMENT_NAMES[e]}珠不足 3 顆)")
        if g.count_op in (">=", "=="):
            usable = sum(popcount(m[e]) for e in range(6) if popcount(m[e]) >= 3)
            if g.count_n > usable:
                out.append(f"盤面最多只能首消 {usable} 粒,達不到 {g.count_n} 粒")
            elif g.count_op == "==" and 0 < g.count_n < 3:
                out.append("首消至少一次 3 粒,無法剛好消 1 或 2 粒")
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
        if g.crosses:
            need = [0] * 6
            for e in g.crosses:
                if e >= 0:
                    need[e] += 5
            for e in range(6):
                if need[e] > popcount(m[e]):
                    out.append(f"十字盾需要 {need[e]} 顆{ELEMENT_NAMES[e]}珠,盤面只有 {popcount(m[e])} 顆")
            if sum(popcount(m[e]) // 5 for e in range(6)) < len(g.crosses):
                out.append("可用珠數不足以排出指定數量的十字")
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

        for e in sorted(g.forbid_elements):
            n = popcount(by_elem[e])
            check(f"不消{ELEMENT_NAMES[e]}", n == 0, max(0.0, 1 - n / 10))
        if masks[ELEC]:
            em = masks[ELEC]
            ok = em & cleared == em
            partial = 0.0 if ok else (0.6 * popcount(em & cleared) / popcount(em)
                                      + 0.4 * alignment(masks, em))
            check(f"電擊珠全消({popcount(em)} 顆)", ok, partial)
        if g.count_op:
            total, n = popcount(cleared), g.count_n
            ok = {">=": total >= n, "==": total == n, "<=": total <= n}[g.count_op]
            partial = total / max(n, 1) if g.count_op == ">=" else max(0.0, 1 - abs(total - n) / 10)
            check(f"首消{COUNT_LABELS[g.count_op]} {n} 粒", ok, partial)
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
        if g.crosses:
            found = match_crosses(groups, g.crosses, g.cross_exact)
            partial = 0.0
            if len(found) < len(g.crosses):
                partial = 0.6 * cross_progress(masks, g.crosses) + 0.3 * len(found) / len(g.crosses)
            # 每個十字各佔一個條件,完成一個就有明顯加分
            for slot, want in enumerate(g.crosses):
                label = "任意" if want < 0 else ELEMENT_NAMES[want]
                number = f" {slot + 1}" if len(g.crosses) > 1 else ""
                check(f"{label}十字{number}", slot in found, partial)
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


def apply_path(cells, path):
    """回傳沿路徑轉完後的盤面(新清單)。拼圖盾格是固定位置,不跟著珠子移動。"""
    order = final_order(path, len(cells))
    return [replace(cells[src], puzzle=cells[i].puzzle) for i, src in enumerate(order)]


def final_order(path, size=CELLS):
    """order[位置] = 轉完後該位置的珠子原本在哪一格。"""
    order = list(range(size))
    for a, b in zip(path, path[1:]):
        order[a], order[b] = order[b], order[a]
    return order


def _distance(masks, target):
    """目標十字(位置遮罩, 屬性)清單還差多遠:每個缺格到最近可用同色珠的步距總和。"""
    used = 0
    for pattern, elem in target:
        used |= pattern & masks[elem]
    total = 0
    for pattern, elem in target:
        missing = pattern & ~masks[elem]
        while missing:
            front = missing & -missing
            missing ^= front
            source = masks[elem] & ~used
            if not source:
                return 99
            dist = 0
            while not front & source:
                front = _dilate(front) & FULL
                dist += 1
            hit = front & source
            used |= hit & -hit
            total += dist
    return total


def cross_targets(masks, wanted, blocked, limit):
    """挑出最容易排出的幾組十字擺放位置。"""
    def options(want):
        for index, pattern in enumerate(CROSSES):
            for elem in (range(6) if want < 0 else (want,)):
                # 鎖定格本身顏色不對,就不可能排在這裡
                if popcount(masks[elem]) >= 5 and not pattern & blocked & ~masks[elem]:
                    yield index, pattern, elem

    if len(wanted) == 1:
        targets = [((p, e),) for _, p, e in options(wanted[0])]
    else:
        allowed = {(a, b): touching for a, b, touching in CROSS_PAIRS}
        targets, seen = [], set()
        for i, p, e in options(wanted[0]):
            for j, q, f in options(wanted[1]):
                touching = allowed.get((i, j))
                key = frozenset(((p, e), (q, f)))
                if touching is None or (touching and e == f) or key in seen:
                    continue
                if e == f and popcount(masks[e]) < 10:
                    continue
                seen.add(key)
                targets.append(((p, e), (q, f)))
    return sorted(targets, key=lambda t: _distance(masks, t))[:limit]


def _beam(ev, starts, adj, beam_width, max_steps, deadline, stop_event, target=None):
    """單次 Beam Search,回傳 (含步數懲罰的分數, 路徑鏈結, masks) 或 None。"""
    # 節點: (分數, masks, 目前位置, 前一位置, 路徑鏈結)
    beam = [(0, ev.start_masks, i, -1, (i, None)) for i in starts]
    end = ev.goals.end_cell
    best = None
    cache = {}

    for depth in range(1, max_steps + 1):
        candidates = {}
        for n, (_, masks, pos, prev, chain) in enumerate(beam):
            if n % 32 == 0:
                if stop_event is not None and stop_event.is_set():
                    return None
                if best and time.perf_counter() > deadline:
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
                    score = ev.evaluate(new)[0]
                    if target:
                        score -= _distance(new, target) * 2000
                    cache[new] = score
                link = (nxt, chain)
                rank = score
                if end >= 0:  # 讓束內保留離終點近的節點
                    rank -= (abs(nxt // COLS - end // COLS) + abs(nxt % COLS - end % COLS)) * 60
                candidates[key] = (rank, new, nxt, pos, link)
                value = score - depth * 3   # 路徑長度懲罰
                # 有指定終點時,只有停在終點的路徑才算數
                if (end < 0 or nxt == end) and (best is None or value > best[0]):
                    best = (value, link, new)
        if not candidates or (best and time.perf_counter() > deadline):
            break
        beam = sorted(candidates.values(), key=lambda s: s[0], reverse=True)[:beam_width]
        if len(cache) > 400000:
            cache.clear()
    return best


def solve(cells, goals: Goals, beam_width=1500, max_steps=50, time_limit=6.0, stop_event=None):
    """搜尋轉珠路徑。回傳 Solution;被中止或無路可走時回傳 None。

    有十字盾時,先針對幾組最有希望的擺放位置逐一搜尋,最後再做一次一般搜尋。
    """
    t0 = time.perf_counter()
    deadline = t0 + time_limit
    ev = Evaluator(cells, goals)
    free = [i for i in range(CELLS) if not ev.blocked >> i & 1]
    adj = {i: [j for j in neighbors(i) if not ev.blocked >> j & 1] for i in free}

    starts = free
    if goals.start_cell >= 0:
        starts = [goals.start_cell] if goals.start_cell in adj else []
    if not starts or (goals.end_cell >= 0 and goals.end_cell not in adj):
        return None

    targets = []
    if goals.crosses:
        targets = cross_targets(ev.start_masks, goals.crosses, ev.blocked, 12)

    best, best_rank = None, None
    for target in targets + [None]:
        now = time.perf_counter()
        if best and now > deadline:
            break
        width = beam_width if target is None else max(100, beam_width // 4)
        found = _beam(ev, starts, adj, width, max_steps, deadline, stop_event, target)
        if stop_event is not None and stop_event.is_set():
            return None
        if found is None:
            continue
        # 比較不同輪次的結果時,不含目標距離扣分
        score, combos, status = ev.evaluate(found[2], detail=True)
        steps, link = 0, found[1]
        while link[1]:
            steps, link = steps + 1, link[1]
        rank = (sum(ok for _, ok in status), score - steps * 3)
        if best_rank is None or rank > best_rank:
            best, best_rank = found, rank
        # 盾牌全部達成且已比較過數個位置,就不必再試
        if target is not None and all(ok for _, ok in status) and now - t0 > time_limit * 0.4:
            break

    if best is None:
        return None
    path, link = [], best[1]
    while link:
        path.append(link[0])
        link = link[1]
    path.reverse()
    _, combos, status = ev.evaluate(best[2], detail=True)
    # 起終點是硬性條件,能回傳路徑就代表已符合
    if goals.start_cell >= 0:
        status.append((f"起點 {cell_name(goals.start_cell)}", path[0] == goals.start_cell))
    if goals.end_cell >= 0:
        status.append((f"終點 {cell_name(goals.end_cell)}", path[-1] == goals.end_cell))
    return Solution(path, combos, status, time.perf_counter() - t0)
