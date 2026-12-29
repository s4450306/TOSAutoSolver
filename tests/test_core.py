"""核心邏輯測試:python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import threading
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import controller  # noqa: E402
import solver  # noqa: E402
import vision  # noqa: E402
from board import Cell  # noqa: E402

CODE = {"W": 0, "F": 1, "G": 2, "L": 3, "D": 4, "H": 5, "?": 6}


def board(*rows):
    return [Cell(element=CODE[ch], confidence=1.0) for row in rows for ch in row]


def groups(cells):
    return solver.find_groups(solver.Evaluator(cells, solver.Goals()).start_masks)


RANDOM = board("WFGLDH", "FGLDHW", "GWFHWL", "LDWGFD", "WHFLGF")


class MatchRules(unittest.TestCase):
    def test_no_match(self):
        self.assertEqual(groups(board("WWFFGG", "FFGGWW", "WWFFGG", "FFGGWW", "WWFFGG")), [])

    def test_adjacent_same_color_merge(self):
        cells = board("WWWFGL", "WWWGLF", "FGLDHD", "GLDHFH", "LDHFGF")
        self.assertEqual(len(groups(cells)), 1)

    def test_separate_and_no_wrap(self):
        cells = board("FGLDWW", "WDHFGL", "FGLDHF", "GLDHFG", "LDHFGL")
        self.assertEqual(groups(cells), [])  # 跨列不可相連
        cells = board("WWWFFF", "GLDHGL", "WWWFGL", "GLDHGD", "LDHFDH")
        self.assertEqual(len(groups(cells)), 4)


class Search(unittest.TestCase):
    def check_legal(self, sol, blocked=()):
        for a, b in zip(sol.path, sol.path[1:]):
            self.assertIn(b, list(solver.neighbors(a)))
        self.assertFalse(set(sol.path) & set(blocked))

    def test_finds_combos_and_replay(self):
        goals = solver.Goals()
        sol = solver.solve(RANDOM, goals, beam_width=200, max_steps=25, time_limit=5)
        self.assertGreaterEqual(sol.combos, 3)
        self.check_legal(sol)
        masks = solver.Evaluator(RANDOM, goals).start_masks
        for a, b in zip(sol.path, sol.path[1:]):
            masks = solver.swap(masks, a, b)
        self.assertEqual(len(solver.find_groups(masks)), sol.combos)

    def test_blocked_cells(self):
        cells = [Cell(**vars(c)) for c in RANDOM]
        cells[7].frozen = cells[20].weathered = True
        sol = solver.solve(cells, solver.Goals(), beam_width=100, max_steps=20, time_limit=5)
        self.check_legal(sol, blocked=(7, 20))

    def test_exact_combo_and_full_clear(self):
        goals = solver.Goals(combo_mode="exact", combo_exact=2, clear_elements={0})
        sol = solver.solve(RANDOM, goals, beam_width=1500, max_steps=30, time_limit=30)
        self.assertTrue(all(ok for _, ok in sol.status), sol.status)

    def test_puzzle(self):
        cells = [Cell(**vars(c)) for c in RANDOM]
        for i in (24, 25, 26):
            cells[i].puzzle = True
        sol = solver.solve(cells, solver.Goals(puzzle=True), beam_width=1500, max_steps=30, time_limit=30)
        self.assertIn(("拼圖盾", True), sol.status)

    def test_stop_and_all_blocked(self):
        ev = threading.Event()
        ev.set()
        self.assertIsNone(solver.solve(RANDOM, solver.Goals(), stop_event=ev))
        cells = [Cell(element=0, frozen=True) for _ in range(30)]
        self.assertIsNone(solver.solve(cells, solver.Goals()))


def cross2(a, b):
    return (("cross", a), ("cross", b))


class ShapeShield(unittest.TestCase):
    def test_match_and_merge(self):
        two = board("FWFFWF", "WWWWWW", "GWGGWG", "LDHLDH", "DHLDHL")
        g = groups(two)
        self.assertEqual(len(g), 1)  # 第 2 列整排相連,併成 1 組
        self.assertEqual(len(solver.match_shapes(g, cross2(0, 0), False)), 1)
        apart = board("FWFGLD", "WWWDHG", "GWGFWL", "LDHWWW", "DHLGWF")
        g = groups(apart)
        self.assertEqual(len(solver.match_shapes(g, cross2(0, 0), False)), 2)
        self.assertEqual(len(solver.match_shapes(g, cross2(0, 1), False)), 1)

    def test_t_and_l(self):
        t = groups(board("WWWGLD", "FWDLGH", "GWLDHF", "LDHFGL", "DHFGLD"))
        self.assertTrue(solver.match_shapes(t, (("t", 0),), True))
        self.assertFalse(solver.match_shapes(t, (("l", 0),), False))
        ell = groups(board("WFDGLD", "WFDLGH", "WWWDHF", "LDHFGL", "DHFGLD"))
        self.assertTrue(solver.match_shapes(ell, (("l", 0),), True))
        self.assertFalse(solver.match_shapes(ell, (("t", 0),), False))
        self.assertEqual({k: len(v) for k, v in solver.SHAPES.items() if k in "tl"},
                         {"t": 48, "l": 48})

    def test_exact(self):
        big = board("FWFGLD", "WWWWHG", "GWGFDL", "LDHLDH", "DHLDHL")
        self.assertTrue(solver.match_shapes(groups(big), (("cross", 0),), False))
        self.assertEqual(solver.match_shapes(groups(big), (("cross", 0),), True), {})

    def test_search_shapes(self):
        cells = board("WFGWDF", "FWLWFW", "GFWHFL", "WDFGWF", "FHWLGW")
        for wanted in (cross2(0, 1), (("t", 0), ("l", 1))):
            goals = solver.Goals(shapes=wanted)
            sol = solver.solve(cells, goals, beam_width=1500, max_steps=60, time_limit=30)
            self.assertEqual([ok for _, ok in sol.status], [True, True], sol.status)
            final = solver.apply_path(cells, sol.path)
            self.assertEqual(len(solver.match_shapes(groups(final), wanted, False)), 2)

    def test_puzzle_stays_in_place(self):
        cells = [Cell(**vars(c)) for c in RANDOM]
        cells[0].puzzle = True
        final = solver.apply_path(cells, [0, 1, 2])
        self.assertTrue(final[0].puzzle)
        self.assertFalse(final[2].puzzle)
        self.assertEqual(final[2].element, cells[0].element)


class RoleRune(unittest.TestCase):
    def test_entry_end_and_clear(self):
        goals = solver.Goals(role_col=2, role_element=1, end_cell=26)
        sol = solver.solve(RANDOM, goals, beam_width=1500, max_steps=50, time_limit=20)
        self.assertEqual((sol.path[0], sol.path[-1]), (2, 26))
        self.assertTrue(all(ok for _, ok in sol.status), sol.status)
        final = solver.apply_path(RANDOM, sol.path, goals)
        self.assertEqual(final[26].element, 1)  # 角色珠停在指定格
        cleared = 0
        for _, mask in groups(final):
            cleared |= mask
        self.assertTrue(cleared >> 26 & 1)
        # 進場格原本的珠子被角色珠取代
        expected = sorted([c.element for c in RANDOM[:2] + RANDOM[3:]] + [1])
        self.assertEqual(sorted(c.element for c in final), expected)

    def test_points_and_steps(self):
        points = controller.path_points([2, 8], (0, 100, 600, 500), team_y=40)
        self.assertEqual(points, [(250.0, 40), (250.0, 150.0), (250.0, 250.0)])
        short = controller.max_steps_within_time(dict(config.DEFAULTS, drag_time_limit_s=4.5))
        long = controller.max_steps_within_time(dict(config.DEFAULTS, drag_time_limit_s=10))
        self.assertGreater(long, short * 2)


class StartAndCount(unittest.TestCase):
    def test_fixed_start_and_end(self):
        for start, end in ((0, 29), (14, 14), (29, 0), (5, 6)):
            goals = solver.Goals(start_cell=start, end_cell=end)
            sol = solver.solve(RANDOM, goals, beam_width=600, max_steps=40, time_limit=20)
            self.assertEqual((sol.path[0], sol.path[-1]), (start, end))
            self.assertTrue(all(ok for _, ok in sol.status))
            self.assertGreaterEqual(sol.combos, 3)

    def test_blocked_start(self):
        cells = [Cell(**vars(c)) for c in RANDOM]
        cells[3].frozen = True
        self.assertIsNone(solver.solve(cells, solver.Goals(start_cell=3)))

    def test_count_shield(self):
        for op, n in ((">=", 18), ("==", 9), ("<=", 6)):
            goals = solver.Goals(count_op=op, count_n=n)
            sol = solver.solve(RANDOM, goals, beam_width=1500, max_steps=40, time_limit=20)
            self.assertTrue(sol.status[0][1], (op, n, sol.status))
            final = solver.apply_path(RANDOM, sol.path)
            total = sum(solver.popcount(m) for _, m in groups(final))
            self.assertTrue({">=": total >= n, "==": total == n, "<=": total <= n}[op])


class ElectricAndForbid(unittest.TestCase):
    def test_electric_untouched_and_cleared(self):
        cells = [Cell(**vars(c)) for c in RANDOM]
        marked = (7, 22)
        for i in marked:
            cells[i].electric = True
        sol = solver.solve(cells, solver.Goals(avoid_interference=False), beam_width=1500,
                           max_steps=50, time_limit=20)
        self.assertEqual(sol.status, [("電擊珠全消(2 顆)", True)])
        self.assertFalse(set(sol.path) & set(marked))
        cleared = 0
        for _, mask in groups(solver.apply_path(cells, sol.path)):
            cleared |= mask
        self.assertTrue(all(cleared >> i & 1 for i in marked))

    def test_forbid(self):
        goals = solver.Goals(forbid_elements={0, 1})
        sol = solver.solve(RANDOM, goals, beam_width=1500, max_steps=40, time_limit=20)
        self.assertTrue(all(ok for _, ok in sol.status), sol.status)
        found = {e for e, _ in groups(solver.apply_path(RANDOM, sol.path))}
        self.assertFalse(found & {0, 1})

    def test_conflict_warning(self):
        goals = solver.Goals(forbid_elements={0}, require_elements={0})
        self.assertTrue(solver.Evaluator(RANDOM, goals).warnings())


class Strict(unittest.TestCase):
    def test_retry_until_passed(self):
        goals = solver.Goals(count_op=">=", count_n=18)
        sol = solver.solve(RANDOM, goals, beam_width=50, max_steps=40, time_limit=10,
                           require_all=True, strict_limit=40)
        self.assertTrue(solver.all_passed(sol), sol.status)

    def test_impossible_reports_failure(self):
        goals = solver.Goals(count_op=">=", count_n=30)
        sol = solver.solve(RANDOM, goals, beam_width=30, max_steps=8, time_limit=2,
                           require_all=True, strict_limit=8)
        self.assertFalse(solver.all_passed(sol))
        self.assertFalse(solver.all_passed(None))


class Diagonal(unittest.TestCase):
    def test_moves_and_corners(self):
        self.assertEqual(sorted(solver.moves(7, 0, False)), [1, 6, 8, 13])
        self.assertEqual(sorted(solver.moves(7, 0, True)), [0, 1, 2, 6, 8, 12, 13, 14])
        # 第 1 格鎖定:不能走上去,也不能斜穿它的轉角到 0 或 2
        self.assertEqual(sorted(solver.moves(7, 1 << 1, True)), [6, 8, 12, 13, 14])

    def test_off_by_default_and_time_budget(self):
        sol = solver.solve(RANDOM, solver.Goals(), beam_width=200, max_steps=20, time_limit=10)
        self.assertFalse(any(solver.is_diagonal(a, b) for a, b in zip(sol.path, sol.path[1:])))
        goals = solver.Goals(diagonal=True, diag_cost=1.32)
        sol = solver.solve(RANDOM, goals, beam_width=600, max_steps=20, time_limit=20)
        pairs = list(zip(sol.path, sol.path[1:]))
        self.assertTrue(any(solver.is_diagonal(a, b) for a, b in pairs))
        self.assertLessEqual(sum(1.32 if solver.is_diagonal(a, b) else 1 for a, b in pairs), 20)

    def test_drag_time(self):
        cfg = config.DEFAULTS
        self.assertAlmostEqual(controller.drag_seconds([0, 1], cfg), 0.243)
        self.assertAlmostEqual(controller.drag_seconds([0, 7], cfg), 0.263)


class Stacking(unittest.TestCase):
    def test_cascade_gravity(self):
        # 底列水消除後,上面的火往下掉排成 3 連
        cells = board("GLDHGL", "LDHGLD", "FFGLDH", "DHFLGD", "WWWGHL")
        masks = solver.Evaluator(cells, solver.Goals()).start_masks
        self.assertEqual(len(solver.find_groups(masks)), 1)
        self.assertEqual(solver.cascade(masks)[:2], (1, 3))

    def test_two_waves(self):
        # 中間的水消掉後,上方的火落到下方與另一顆火相連
        cells = board("LDHGLD", "FLDHGL", "FHLDHG", "WWWGDH", "FDGLHD")
        masks = solver.Evaluator(cells, solver.Goals()).start_masks
        first = solver.find_groups(masks)
        self.assertEqual(len(first), 1)
        self.assertEqual(solver.cascade(masks)[:2], (2, 6))

    def test_stack_search_gains_and_keeps_shields(self):
        plain = solver.solve(RANDOM, solver.Goals(), beam_width=600, max_steps=40, time_limit=20)
        goals = solver.Goals(stack=True, forbid_elements={0})
        sol = solver.solve(RANDOM, goals, beam_width=600, max_steps=40, time_limit=30)
        self.assertEqual(plain.total_combos, 0)
        self.assertTrue(all(ok for _, ok in sol.status), sol.status)
        self.assertGreaterEqual(sol.total_combos, sol.combos)


class Keep(unittest.TestCase):
    def check_uncleared(self, cells, goals, attr):
        sol = solver.solve(cells, goals, beam_width=1500, max_steps=40, time_limit=20)
        self.assertTrue(all(ok for _, ok in sol.status), sol.status)
        cleared = 0
        for _, mask in groups(solver.apply_path(cells, sol.path)):
            cleared |= mask
        final = solver.apply_path(cells, sol.path)
        kept = [i for i, c in enumerate(final) if getattr(c, attr)]
        self.assertTrue(kept)
        self.assertFalse(any(cleared >> i & 1 for i in kept))

    def test_marked_runes(self):
        cells = [Cell(**vars(c)) for c in RANDOM]
        for i in (0, 9, 16, 23):
            cells[i].keep = True
        self.check_uncleared(cells, solver.Goals(), "keep")

    def test_kind(self):
        cells = [Cell(**vars(c)) for c in RANDOM]
        for i in (2, 11, 27):
            cells[i].enhanced = True
        self.check_uncleared(cells, solver.Goals(keep_kinds={"enhanced"}), "enhanced")

    def test_conflict_warning(self):
        cells = [Cell(**vars(c)) for c in RANDOM]
        cells[0].keep = cells[0].electric = True
        self.assertTrue(solver.Evaluator(cells, solver.Goals()).warnings())


class Vision(unittest.TestCase):
    def synthetic(self):
        hues = [105, 3, 60, 25, 140, 165]
        img = np.full((500, 600, 3), 30, np.uint8)
        expected = []
        for i in range(30):
            e = i % 6
            expected.append(e)
            color = cv2.cvtColor(np.uint8([[[hues[e], 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
            center = (i % 6 * 100 + 50, i // 6 * 100 + 50)
            cv2.circle(img, center, 45, [int(v) for v in color], -1)
        return img, expected

    def test_hue_and_blank(self):
        img, expected = self.synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            cells, _ = vision.recognize(img, config.DEFAULTS, vision.TemplateStore(tmp))
            self.assertEqual([c.element for c in cells], expected)
            cells, _ = vision.recognize(np.zeros_like(img), config.DEFAULTS, vision.TemplateStore(tmp))
            self.assertTrue(all(c.needs_fix(0.6) for c in cells))

    def test_learned_flags(self):
        img, _ = self.synthetic()
        cv2.putText(img, "*", (35, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
        with tempfile.TemporaryDirectory(prefix="中文") as tmp:
            images = vision.split_cells(img)
            labels = [Cell(element=i % 6, confidence=1.0) for i in range(30)]
            labels[0].enhanced = labels[0].edited = True
            vision.TemplateStore(tmp).learn(images, labels, 0.6)
            cells, _ = vision.recognize(img, config.DEFAULTS, vision.TemplateStore(tmp))
            self.assertTrue(cells[0].enhanced)
            self.assertFalse(cells[6].enhanced)
            self.assertFalse(cells[6].needs_fix(0.6))


class ShapeRecognition(unittest.TestCase):
    def rune(self, hue, symbol, sat=220):
        img = np.full((64, 64, 3), 30, np.uint8)
        color = cv2.cvtColor(np.uint8([[[hue, sat, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        cv2.circle(img, (32, 32), 29, [int(x) for x in color], -1)
        white = (255, 255, 255)
        if symbol == "cross":
            cv2.line(img, (31, 20), (31, 46), white, 4)
            cv2.line(img, (18, 33), (44, 33), white, 4)
        else:
            cv2.circle(img, (31, 33), 11, white, 4)
        return img

    def test_shape_rules(self):
        cfg = config.DEFAULTS
        with tempfile.TemporaryDirectory(prefix="中文") as tmp:
            shapes = vision.ShapeStore(tmp)
            shapes.add(self.rune(25, "cross"), 3)
            shapes.add(self.rune(140, "ring"), 4)
            shapes = vision.ShapeStore(tmp)  # 重新讀檔
            found = shapes.match(self.rune(100, "cross"))  # 顏色不同,圖案相同
            self.assertEqual(found[0], 3)
            unsure = Cell(element=0, confidence=0.2)
            vision.apply_shape(unsure, found, cfg)
            self.assertEqual(unsure.element, 3)
            self.assertFalse(unsure.needs_fix(0.6))
            conflict = Cell(element=4, confidence=0.9)
            vision.apply_shape(conflict, found, cfg)
            self.assertTrue(conflict.needs_fix(0.6))
            # 使用者修正會移除矛盾樣本
            shapes.add(self.rune(25, "cross"), 2, confirmed=True)
            self.assertEqual(shapes.match(self.rune(25, "cross"))[0], 2)
            shapes.clear()
            self.assertIsNone(shapes.match(self.rune(25, "cross")))


class ImageFile(unittest.TestCase):
    def test_save_load_crop(self):
        img, expected = Vision().synthetic()
        with tempfile.TemporaryDirectory(prefix="中文") as tmp:
            path = os.path.join(tmp, "盤面.png")
            vision.save_image(path, img)
            loaded = vision.read_board_image(path)
            self.assertEqual(vision.changed_cells(img, loaded, 30), [])
            # 整張模擬器截圖 → 依校準比例裁切
            full = np.zeros((1000, 600, 3), np.uint8)
            full[400:900] = img
            vision.save_image(path, full)
            cut = vision.read_board_image(path, [0, 0.4, 1, 0.5])
            self.assertEqual(cut.shape, img.shape)
            with self.assertRaises(ValueError):
                vision.read_board_image(path)
            with open(path, "w") as f:
                f.write("x")
            with self.assertRaises(ValueError):
                vision.read_board_image(path)

    def test_changed_cells(self):
        img, _ = Vision().synthetic()
        other = img.copy()
        other[100:200, 200:300] = 255
        self.assertEqual(vision.changed_cells(img, other, 30), [8])


class FakeMouse:
    def __init__(self):
        self.log = []

    def move(self, x, y):
        self.log.append("move")

    def down(self):
        self.log.append("down")

    def up(self):
        self.log.append("up")


class Drag(unittest.TestCase):
    def test_release_always_and_stop(self):
        cfg = dict(config.DEFAULTS, cell_move_ms=2, cell_pause_ms=0, hold_before_ms=1, hold_after_ms=1)
        mouse, stop = FakeMouse(), threading.Event()
        dragger = controller.SafeDragger(mouse, stop)
        self.assertTrue(dragger.drag_path([(0, 0), (10, 0), (10, 10)], cfg))
        self.assertEqual((mouse.log.count("down"), mouse.log.count("up")), (1, 1))
        dragger.emergency_stop()
        mouse.log.clear()
        self.assertFalse(dragger.drag_path([(0, 0), (10, 0)], cfg))
        self.assertEqual(mouse.log, [])

    def test_stop_mid_drag(self):
        cfg = dict(config.DEFAULTS, cell_move_ms=200)
        mouse, stop = FakeMouse(), threading.Event()
        dragger = controller.SafeDragger(mouse, stop)
        threading.Timer(0.35, dragger.emergency_stop).start()
        self.assertFalse(dragger.drag_path([(0, 0)] * 30, cfg))
        self.assertEqual(mouse.log[-1], "up")


if __name__ == "__main__":
    unittest.main()
