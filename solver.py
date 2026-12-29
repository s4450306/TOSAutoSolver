"""首消判定 + Beam Search 路徑搜尋。

盤面以位元遮罩表示:第 r 列第 c 欄對應 bit (r*6+c)。
盾牌只看「首消」。開啟疊珠時另外模擬現有珠子落下,不預測新掉落的珠子。
"""
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache

from board import CELLS, COLS, ELEMENT_NAMES, ROWS, UNKNOWN, Cell

FULL = (1 << CELLS) - 1
_COL0 = sum(1 << (r * COLS) for r in range(ROWS))
_NOT_FIRST = FULL & ~_COL0
_NOT_LAST = FULL & ~(_COL0 << (COLS - 1))
_H_START = sum(1 << (r * COLS + c) for r in range(ROWS) for c in range(COLS - 2))
ENH, ELEC, KEEP = 7, 8, 9  # masks[0..5]=六屬性, [6]=未知, [7]=強化, [8]=電擊, [9]=保留
KIND_NAMES = {"enhanced": "強化珠", "question": "問號珠", "frozen": "冰凍珠", "weathered": "風化珠"}


def bit(r, c):
    return 1 << (r * COLS + c)


def popcount(x):
    return x.bit_count()


def _box_shapes(offsets):
    """把 3x3 內的圖形旋轉 4 個方向,平移到盤面所有位置。"""
    found = []
    for _ in range(4):
        for r in range(ROWS - 2):
            for c in range(COLS - 2):
                mask = sum(bit(r + y, c + x) for y, x in offsets)
                if mask not in found:
                    found.append(mask)
        offsets = [(x, 2 - y) for y, x in offsets]  # 順時針轉 90 度
    return found


def _build_shapes():
    row = [sum(bit(r, c) for c in range(COLS)) for r in range(ROWS)]
    line5 = [sum(bit(r, c + i) for i in range(5)) for r in range(ROWS) for c in range(COLS - 4)]
    line5 += [sum(bit(r + i, c) for i in range(5)) for r in range(ROWS - 4) for c in range(COLS)]
    return {
        "cross": _box_shapes([(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)]),
        "t": _box_shapes([(0, 0), (0, 1), (0, 2), (1, 1), (2, 1)]),
        "l": _box_shapes([(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]),
        "line5": line5,
        "row": row,
    }


SHAPES = _build_shapes()
SHAPE_NAMES = {"cross": "十字", "t": "T字", "l": "L字", "line5": "五連珠", "row": "橫排"}


def _dilate(m):
    return m | ((m & _NOT_LAST) << 1) | ((m & _NOT_FIRST) >> 1) | (m << COLS) | (m >> COLS)


@lru_cache(maxsize=None)
def shape_pairs(first, second):
    """可同時存在的兩個圖形位置 {(a, b): 是否相鄰};相鄰且同屬會併成 1 組。"""
    return {(a, b): bool(_dilate(p) & q)
            for a, p in enumerate(SHAPES[first]) for b, q in enumerate(SHAPES[second])
            if not p & q}


def match_shapes(groups, wanted, exact):
    """形狀盾:回傳 {條件序號: 組別序號},一組 Combo 只能抵一個形狀。

    wanted 為 ((形狀, 屬性), ...),屬性 -1 代表任意,最多 2 個。
    """
    fits = [[k for k, (elem, grp) in enumerate(groups)
             if (want < 0 or elem == want)
             and any(grp == p if exact else p & grp == p for p in SHAPES[name])]
            for name, want in wanted]
    if len(wanted) == 2:
        for a in fits[0]:
            for b in fits[1]:
                if a != b:
                    return {0: a, 1: b}
    for slot, found in enumerate(fits):
        if found:
            return {slot: found[0]}
    return {}


def shape_progress(masks, wanted):
    """距離排出指定形狀還有多遠(0~1),讓搜尋有方向可循。"""
    ranked = []  # 每個條件取最接近的幾個位置 [(顆數, 屬性, 位置序號)]
    for name, want in wanted:
        elems = range(6) if want < 0 else (want,)
        scores = [max((popcount(p & masks[e]), e) for e in elems) + (i,)
                  for i, p in enumerate(SHAPES[name])]
        scores.sort(reverse=True)
        ranked.append(scores[:8])
    sizes = [popcount(SHAPES[name][0]) for name, _ in wanted]
    if len(wanted) == 1:
        return ranked[0][0][0] / sizes[0]
    pairs = shape_pairs(wanted[0][0], wanted[1][0])
    best = max(ranked[0][0][0], ranked[1][0][0])
    for n1, e1, a in ranked[0]:
        for n2, e2, b in ranked[1]:
            touching = pairs.get((a, b))
            if touching is not None:
                total = n1 + n2 - (2 if touching and e1 == e2 else 0)
                best = max(best, total)
    return best / sum(sizes)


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
                grown = _dilate(group) & matched
                if grown == group:
                    break
                group = grown
            groups.append((elem, group))
            matched &= ~group
    return groups


def _column_above(i):
    return sum(1 << j for j in range(i % COLS, i, COLS))


ABOVE = [_column_above(i) for i in range(CELLS)]


def cascade(masks, groups=None):
    """模擬消除後現有珠子落下的連鎖(不補新珠)。

    回傳 (總 Combo, 總消除粒數, 落珠階段被消掉的保留珠數)。
    """
    colors = [*masks[:6], masks[KEEP]]
    if groups is None:
        groups = find_groups(colors)
    combos = cleared = kept = wave = 0
    while groups:
        combos += len(groups)
        gone = 0
        for _, mask in groups:
            gone |= mask
        cleared += popcount(gone)
        if wave:
            kept += popcount(gone & colors[6])
        wave += 1
        while gone:  # 由上往下逐格移除,上方珠子下移一列
            low = gone & -gone
            gone ^= low
            above = ABOVE[low.bit_length() - 1]
            keep_bits = ~(above | low)
            colors = [(m & keep_bits) | ((m & above) << COLS) for m in colors]
        groups = find_groups(colors)
    return combos, cleared, kept


@dataclass
class Goals:
    """盾牌條件。"""
    combo_mode: str = "max"                   # "max" 或 "exact"
    combo_exact: int = 5
    require_elements: set = field(default_factory=set)   # 首消兼:需消到
    clear_elements: set = field(default_factory=set)     # 首消清光:剩 0
    enhanced_elements: set = field(default_factory=set)  # 需消到該屬性強化珠
    enhanced_five: bool = False               # 五色強化
    shapes: tuple = ()                        # 形狀盾,最多 2 個 (形狀, 屬性;-1=任意)
    shape_exact: bool = False                 # 該組須剛好等於形狀
    puzzle: bool = False
    puzzle_same_element: bool = False
    puzzle_single_group: bool = False
    avoid_interference: bool = True
    forbid_elements: set = field(default_factory=set)    # 不可首消的屬性
    start_cell: int = -1        # 起始盾:指定起點格,-1 = 不限
    end_cell: int = -1          # 起始盾:指定終點(放手)格,-1 = 不限
    count_op: str = ""          # 首消粒數盾:"", ">=", "==", "<="
    count_n: int = 0
    role_col: int = -1          # 角色珠:第幾位角色(0~5 = 盤面欄),-1 = 不使用
    role_element: int = 0
    role_clear: bool = True     # 角色珠必須首消
    keep_kinds: set = field(default_factory=set)   # 整類保留不消(KIND_NAMES 的鍵)
    stack: bool = False         # 疊珠:把落珠後的連鎖納入評分
    diagonal: bool = False      # 允許斜轉
    diag_cost: float = 1.0      # 一個斜步耗時相當於幾個直步


COUNT_LABELS = {">=": "至少", "==": "剛好", "<=": "至多"}


def cell_name(i):
    return f"{i // COLS + 1}列{i % COLS + 1}欄"


class Evaluator:
    def __init__(self, cells, goals: Goals):
        self.goals = goals
        masks = [0] * 10
        for i, c in enumerate(cells):
            masks[c.element] |= 1 << i
            if c.enhanced:
                masks[ENH] |= 1 << i
            if c.electric:
                masks[ELEC] |= 1 << i
            if c.keep or any(getattr(c, kind) for kind in goals.keep_kinds):
                masks[KEEP] |= 1 << i
        # 電擊珠:路徑一律不可碰;冰凍/風化依開關
        self.blocked = masks[ELEC]
        if goals.avoid_interference:
            self.blocked |= sum(1 << i for i, c in enumerate(cells) if c.frozen or c.weathered)
        if goals.role_col >= 0:  # 角色珠從第一列進場,原本那顆被移除
            keep = ~(1 << goals.role_col)
            masks = [m & keep for m in masks]
            masks[goals.role_element] |= 1 << goals.role_col
        self.start_masks = tuple(masks)
        self.puzzle_mask = sum(1 << i for i, c in enumerate(cells) if c.puzzle)

    def forbidden_marks(self):
        """回傳不能走到卻被指定為起點/終點/進場點的格子名稱。"""
        g = self.goals
        entry = g.role_col if g.role_col >= 0 else g.start_cell
        return [f"{name}({cell_name(i)})" for name, i in (("起點", entry), ("終點", g.end_cell))
                if i >= 0 and self.blocked >> i & 1]

    def warnings(self):
        """找出「理論上不可能達成」的條件,事先提醒。"""
        g, m, out = self.goals, self.start_masks, []
        wanted = g.require_elements | g.clear_elements | g.enhanced_elements
        wanted |= set(range(5)) if g.enhanced_five else set()
        wanted |= {e for _, e in g.shapes if e >= 0}
        wanted |= {e for e in range(6) if m[ELEC] & m[e]}
        if g.role_col >= 0 and g.role_clear:
            wanted.add(g.role_element)
        for e in sorted(wanted & g.forbid_elements):
            out.append(f"{ELEMENT_NAMES[e]}珠設為禁消,但其他條件需要消除它")
        if g.role_col >= 0 and g.start_cell >= 0:
            out.append("使用角色珠時由角色起手,「起點」標記會被忽略")
        if m[ELEC] & m[KEEP]:
            out.append("有電擊珠同時被設為保留,兩者無法同時達成")
        for e in sorted(g.clear_elements):
            if m[KEEP] & m[e]:
                out.append(f"有{ELEMENT_NAMES[e]}珠設為保留,無法全消{ELEMENT_NAMES[e]}")
        if g.enhanced_elements or g.enhanced_five:
            need = set(g.enhanced_elements) | (set(range(5)) if g.enhanced_five else set())
            for e in sorted(need):
                if m[e] & m[ENH] and not m[e] & m[ENH] & ~m[KEEP]:
                    out.append(f"{ELEMENT_NAMES[e]}強化珠全部設為保留,無法消到")
        if m[ELEC] & m[UNKNOWN]:
            out.append("有電擊珠屬性未知,無法消除")
        for e in range(6):
            if m[ELEC] & m[e] and popcount(m[e]) < 3:
                out.append(f"電擊{ELEMENT_NAMES[e]}珠無法消除({ELEMENT_NAMES[e]}珠不足 3 顆)")
        for i in range(CELLS):
            if m[ELEC] >> i & 1:  # 每條 3 連線上,不能動的格子顏色都要相同
                e = next((e for e in range(6) if m[e] >> i & 1), None)
                if e is not None and all(line & self.blocked & ~m[e] for line in LINES[i]):
                    out.append(f"{cell_name(i)}的電擊珠被鎖定格擋住,無法消除")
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
        if g.shapes:
            need = [0] * 6
            for name, e in g.shapes:
                size = popcount(SHAPES[name][0])
                if e >= 0:
                    need[e] += size
                elif all(popcount(m[k]) < size for k in range(6)):
                    out.append(f"珠數不足,無法排出{SHAPE_NAMES[name]}")
            for e in range(6):
                if need[e] > popcount(m[e]):
                    out.append(f"形狀盾需要 {need[e]} 顆{ELEMENT_NAMES[e]}珠,"
                               f"盤面只有 {popcount(m[e])} 顆")
        if g.puzzle and not self.puzzle_mask:
            out.append("已勾選拼圖盾,但尚未標記任何拼圖格")
        return out

    def evaluate(self, masks, detail=False, pos=-1):
        """回傳 (分數, combos, 盾牌狀態清單)。pos 是手上珠子目前的位置。"""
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
        if masks[KEEP]:
            total = popcount(masks[KEEP])
            used = popcount(masks[KEEP] & cleared)
            check(f"保留珠不消({total} 顆)", used == 0, 1 - used / total)
        if masks[ELEC]:
            em = masks[ELEC]
            ok = em & cleared == em
            partial = 0.0 if ok else (0.6 * popcount(em & cleared) / popcount(em)
                                      + 0.4 * alignment(masks, em))
            check(f"電擊珠全消({popcount(em)} 顆)", ok, partial)
        if g.role_col >= 0 and g.role_clear and pos >= 0:
            end = g.end_cell
            if end < 0:
                ok = cleared >> pos & 1
                check("角色珠首消", ok, 0.0 if ok else alignment(masks, 1 << pos) * 0.8)
            else:  # 角色珠最後停在終點:先把終點旁的同色珠排好,再走過去
                ok = pos == end and cleared >> end & 1
                others = ~(1 << end) & masks[g.role_element]
                ready = max(popcount(line & others) for line in LINES[end]) / 2
                check("角色珠首消", ok, ready * 0.9)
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
        if g.shapes:
            found = match_shapes(groups, g.shapes, g.shape_exact)
            partial = 0.0
            if len(found) < len(g.shapes):
                partial = 0.6 * shape_progress(masks, g.shapes) + 0.3 * len(found) / len(g.shapes)
            # 每個形狀各佔一個條件,完成一個就有明顯加分
            for slot, (name, want) in enumerate(g.shapes):
                label = "任意" if want < 0 else ELEMENT_NAMES[want]
                number = f" {slot + 1}" if len(g.shapes) > 1 else ""
                check(f"{label}{SHAPE_NAMES[name]}{number}", slot in found, partial)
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
        if g.stack and groups:  # 權重遠小於盾牌,不會犧牲首消條件
            total_combos, total_cleared, kept_lost = cascade(masks, groups)
            score += (total_combos - combos) * 900 + total_cleared * 40 - kept_lost * 2000
        return score, combos, status


@dataclass
class Solution:
    path: list          # 依序經過的格子索引(含起點)
    combos: int
    status: list        # [(盾牌名稱, 是否達成)]
    elapsed: float
    total_combos: int = 0   # 以下三項含落珠連鎖(僅疊珠時計算)
    total_cleared: int = 0
    kept_lost: int = 0

    @property
    def steps(self):
        return len(self.path) - 1


_STRAIGHT = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIAGONAL = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def is_diagonal(a, b):
    return a // COLS != b // COLS and a % COLS != b % COLS


def neighbors(i, diagonal=False):
    r, c = divmod(i, COLS)
    for dr, dc in _STRAIGHT + _DIAGONAL if diagonal else _STRAIGHT:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS:
            yield nr * COLS + nc


def moves(i, blocked, diagonal):
    """從 i 可走到的格子。斜步會擦過兩個轉角格,轉角是鎖定/電擊珠時不走。"""
    found = []
    for j in neighbors(i, diagonal):
        if blocked >> j & 1:
            continue
        if is_diagonal(i, j):
            corners = (i // COLS * COLS + j % COLS, j // COLS * COLS + i % COLS)
            if any(blocked >> k & 1 for k in corners):
                continue
        found.append(j)
    return found


def swap(masks, a, b):
    """交換 a、b 兩格,回傳新的遮罩 tuple。"""
    pair = (1 << a) | (1 << b)
    return tuple([m ^ pair if ((m >> a) ^ (m >> b)) & 1 else m for m in masks])


def final_order(path, size=CELLS):
    """order[位置] = 轉完後該位置的珠子原本在哪一格。"""
    order = list(range(size))
    for a, b in zip(path, path[1:]):
        order[a], order[b] = order[b], order[a]
    return order


def apply_path(cells, path, goals=None):
    """回傳沿路徑轉完後的盤面(新清單)。拼圖盾格是固定位置,不跟著珠子移動。"""
    start = list(cells)
    if goals is not None and goals.role_col >= 0:
        start[path[0]] = Cell(element=goals.role_element, confidence=1.0)
    order = final_order(path, len(cells))
    return [replace(start[src], puzzle=cells[i].puzzle) for i, src in enumerate(order)]


def _distance(masks, target, blocked=0):
    """目標圖形(位置遮罩, 屬性)清單還差多遠:每個缺格到最近可用同色珠的步距總和。"""
    used = 0
    for pattern, elem in target:
        used |= pattern & masks[elem]
    total = 0
    for pattern, elem in target:
        missing = pattern & ~masks[elem]
        while missing:
            front = missing & -missing
            missing ^= front
            source = masks[elem] & ~used & ~blocked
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


def shape_targets(masks, wanted, blocked, limit):
    """挑出最容易排出的幾組圖形擺放位置。"""
    def options(name, want):
        size = popcount(SHAPES[name][0])
        found = [(_distance(masks, ((p, e),)), i, p, e)
                 for i, p in enumerate(SHAPES[name])
                 for e in (range(6) if want < 0 else (want,))
                 # 鎖定格本身顏色不對,就不可能排在這裡
                 if popcount(masks[e]) >= size and not p & blocked & ~masks[e]]
        return sorted(found)[:40]

    if len(wanted) == 1:
        return [((p, e),) for _, _, p, e in options(*wanted[0])][:limit]
    pairs = shape_pairs(wanted[0][0], wanted[1][0])
    targets = {}
    for _, i, p, e in options(*wanted[0]):
        for _, j, q, f in options(*wanted[1]):
            touching = pairs.get((i, j))
            if touching is None or (touching and e == f):
                continue
            key = frozenset(((p, e), (q, f)))
            if key not in targets:
                targets[key] = ((p, e), (q, f))
    return sorted(targets.values(), key=lambda t: _distance(masks, t))[:limit]


def electric_targets(masks, blocked, bases, limit):
    """為每顆電擊珠挑一條 3 連線,組合成目標(可接在形狀盾目標後面)。"""
    targets = list(bases) or [()]
    for i in range(CELLS):
        if not masks[ELEC] >> i & 1:
            continue
        elem = next((e for e in range(6) if masks[e] >> i & 1), None)
        if elem is None or popcount(masks[elem]) < 3:
            continue
        lines = [line for line in LINES[i] if not line & blocked & ~masks[elem]]
        if not lines:
            continue
        grown = [t + ((line, elem),) for t in targets for line in lines]
        targets = sorted(grown, key=lambda t: _distance(masks, t, blocked))[:limit * 2]
    return [t for t in targets if t][:limit]


def _beam(ev, starts, adj, beam_width, max_steps, deadline, stop_event, target=None):
    """單次 Beam Search,回傳 (含步數懲罰的分數, 路徑鏈結, masks) 或 None。"""
    # 節點: (分數, masks, 目前位置, 前一位置, 路徑鏈結, 已耗時)
    beam = [(0, ev.start_masks, i, -1, (i, None), 0.0) for i in starts]
    goals = ev.goals
    end = ev.goals.end_cell
    by_position = ev.goals.role_col >= 0 and ev.goals.role_clear
    best, best_depth = None, 0
    cache = {}

    for depth in range(1, max_steps + 1):
        candidates = {}
        for n, (_, masks, pos, prev, chain, used) in enumerate(beam):
            if n % 32 == 0:
                if stop_event is not None and stop_event.is_set():
                    return None
                if best and time.perf_counter() > deadline:
                    break
            for nxt in adj[pos]:
                if nxt == prev:      # 不走回頭路
                    continue
                cost = used + (goals.diag_cost if goals.diagonal and is_diagonal(pos, nxt) else 1.0)
                if cost > max_steps + 1e-9:
                    continue
                new = swap(masks, pos, nxt)
                key = (new, nxt)
                if key in candidates and candidates[key][5] <= cost:
                    continue
                cache_key = key if by_position else new
                score = cache.get(cache_key)
                if score is None:
                    score = ev.evaluate(new, pos=nxt)[0]
                    if target:
                        score -= _distance(new, target, ev.blocked) * 2000
                    cache[cache_key] = score
                link = (nxt, chain)
                rank = score
                if end >= 0:  # 讓束內保留離終點近的節點
                    dr, dc = abs(nxt // COLS - end // COLS), abs(nxt % COLS - end % COLS)
                    rank -= (max(dr, dc) if goals.diagonal else dr + dc) * 60
                candidates[key] = (rank, new, nxt, pos, link, cost)
                value = score - cost * 3    # 路徑耗時懲罰
                # 有指定終點時,只有停在終點的路徑才算數
                if (end < 0 or nxt == end) and (best is None or value > best[0]):
                    best, best_depth = (value, link, new), depth
        if not candidates or (best and time.perf_counter() > deadline):
            break
        if best and depth - best_depth > 40:  # 很久沒進步就不再加長
            break
        beam = sorted(candidates.values(), key=lambda s: s[0], reverse=True)[:beam_width]
        if len(cache) > 400000:
            cache.clear()
    return best


def all_passed(solution):
    return solution is not None and all(ok for _, ok in solution.status)


def solve(cells, goals: Goals, beam_width=1500, max_steps=50, time_limit=6.0, stop_event=None,
          require_all=False, strict_limit=90.0):
    """搜尋轉珠路徑。require_all 時,未全部達成就加大搜尋範圍重試。

    仍可能回傳未達成的最佳路徑,呼叫端須用 all_passed() 把關。
    """
    t0 = time.perf_counter()
    best = _search(cells, goals, beam_width, max_steps, time_limit, stop_event)
    if not require_all:
        return best
    for scale in (2, 4, 8):
        remaining = strict_limit - (time.perf_counter() - t0)
        if all_passed(best) or remaining <= 1:
            break
        found = _search(cells, goals, beam_width * scale, max_steps,
                        min(remaining, time_limit * scale), stop_event)
        if stop_event is not None and stop_event.is_set():
            return None
        if found and (best is None or sum(ok for _, ok in found.status)
                      > sum(ok for _, ok in best.status)):
            best = found
    if best:
        best.elapsed = time.perf_counter() - t0
    return best


def _search(cells, goals, beam_width, max_steps, time_limit, stop_event):
    """單輪搜尋。回傳 Solution;被中止或無路可走時回傳 None。

    有形狀盾或電擊珠時,先針對幾組最有希望的擺放位置逐一搜尋,最後再做一次一般搜尋。
    """
    t0 = time.perf_counter()
    deadline = t0 + time_limit
    ev = Evaluator(cells, goals)
    free = [i for i in range(CELLS) if not ev.blocked >> i & 1]
    adj = {i: moves(i, ev.blocked, goals.diagonal) for i in free}

    starts = free
    entry = goals.role_col if goals.role_col >= 0 else goals.start_cell
    if entry >= 0:
        starts = [entry] if entry in adj else []
    if not starts or (goals.end_cell >= 0 and goals.end_cell not in adj):
        return None

    targets = []
    if goals.shapes:
        targets = shape_targets(ev.start_masks, goals.shapes, ev.blocked, 12)
    if ev.start_masks[ELEC]:
        targets = electric_targets(ev.start_masks, ev.blocked, targets, 12)

    best, best_rank = None, None
    for target in targets + [None]:
        now = time.perf_counter()
        if best and now > deadline:
            break
        if target is None:
            width, limit = beam_width, deadline
        else:
            width = max(100, beam_width // 4)
            limit = min(deadline, now + max(1.0, time_limit / 5))
        found = _beam(ev, starts, adj, width, max_steps, limit, stop_event, target)
        if stop_event is not None and stop_event.is_set():
            return None
        if found is None:
            continue
        # 比較不同輪次的結果時,不含目標距離扣分
        steps, link = 0, found[1]
        while link[1]:
            slant = goals.diagonal and is_diagonal(link[0], link[1][0])
            steps, link = steps + (goals.diag_cost if slant else 1), link[1]
        score, _, status = ev.evaluate(found[2], detail=True, pos=found[1][0])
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
    _, combos, status = ev.evaluate(best[2], detail=True, pos=path[-1])
    # 起終點是硬性條件,能回傳路徑就代表已符合
    if goals.role_col >= 0:
        status.append((f"第 {goals.role_col + 1} 位角色起手", path[0] == goals.role_col))
    elif goals.start_cell >= 0:
        status.append((f"起點 {cell_name(goals.start_cell)}", path[0] == goals.start_cell))
    if goals.end_cell >= 0:
        status.append((f"終點 {cell_name(goals.end_cell)}", path[-1] == goals.end_cell))
    solution = Solution(path, combos, status, time.perf_counter() - t0)
    if goals.stack:
        solution.total_combos, solution.total_cleared, solution.kept_lost = cascade(best[2])
    return solution
