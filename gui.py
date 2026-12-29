"""Tkinter 左右雙欄介面。"""
import logging
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import capture
import config
import controller
import presets
import solver
import vision
from board import CELLS, COLS, ELEMENT_NAMES, ROWS, Cell

SHAPE_CHOICES = ["無"] + list(solver.SHAPE_NAMES.values())
SHAPE_KEYS = {v: k for k, v in solver.SHAPE_NAMES.items()}
ROLE_CHOICES = ["無", "1 隊長", "2 隊員", "3 隊員", "4 隊員", "5 隊員", "6 戰友"]
ELEMENT_COLORS = ["#1e88e5", "#e53935", "#43a047", "#f9a825", "#8e24aa", "#ec407a", "#757575"]
NAMES = ELEMENT_NAMES + ["?"]
MODES = [("修正屬性", "element"), ("標記拼圖格", "puzzle"), ("問號珠", "question"),
         ("冰凍珠", "frozen"), ("風化珠", "weathered"), ("強化珠", "enhanced"), ("電擊珠", "electric"), ("保留珠", "keep"),
         ("起點", "start"), ("終點", "end")]


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.cfg = config.load_config()
        self.store = vision.TemplateStore(config.TEMPLATE_DIR)
        self.cells = None          # 目前盤面
        self.cell_images = None
        self.board_img = None      # 擷取時的盤面原圖
        self.solution = None
        self.solution_goals = None
        self.from_file = False     # 目前盤面是否來自圖片檔
        self.puzzle_cells = set()  # 拼圖格位置,換盤面後保留
        self.slots = presets.load_all()
        self.marks = {"start": -1, "end": -1}  # 起始盾位置,換盤面後保留
        self.busy = False
        self.revision = 0          # 盤面/條件版本號
        self.stop_event = threading.Event()
        self.events = queue.Queue()  # 背景執行緒 → GUI
        self.dragger = None
        if capture.IS_WINDOWS:
            self.dragger = controller.SafeDragger(controller.Win32Mouse(), self.stop_event)
        controller.HotkeyWatcher(self.cfg["stop_hotkey_vk"], self.emergency_stop).start()

        # 依螢幕高度決定格子大小,小螢幕也放得下
        self.px = max(60, min(92, (root.winfo_screenheight() - 380) // ROWS))
        root.title("TOS Auto Solver")
        root.report_callback_exception = self.on_tk_error
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._build_ui()
        self.redraw()
        self.refresh_buttons()
        self.set_status("待命中" if self.cfg["board_roi"] else "尚未校準,請先按「校準盤面區間」")
        root.after(50, self.poll_events)

    # ------------------------------------------------------------ 版面
    def _build_ui(self):
        root = self.root
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        left = ttk.Frame(root, padding=8)
        left.grid(row=0, column=0, sticky="nsew")
        self.mode = tk.StringVar(value="element")
        bar = ttk.Frame(left)
        bar.pack(anchor="w")
        for n, (text, value) in enumerate(MODES):
            ttk.Radiobutton(bar, text=text, value=value, variable=self.mode).grid(
                row=n // 5, column=n % 5, sticky="w", padx=3)
        brush_bar = ttk.Frame(left)
        brush_bar.pack(anchor="w", pady=4)
        ttk.Label(brush_bar, text="修正屬性用:").pack(side="left")
        self.brush = tk.IntVar(value=0)
        for i, name in enumerate(ELEMENT_NAMES + ["未知"]):
            tk.Radiobutton(brush_bar, text=name, value=i, variable=self.brush, indicatoron=False,
                           width=4, selectcolor=ELEMENT_COLORS[i]).pack(side="left", padx=1)
        view_bar = ttk.Frame(left)
        view_bar.pack(anchor="w", pady=(0, 4))
        ttk.Label(view_bar, text="預覽:").pack(side="left")
        self.view = tk.StringVar(value="path")
        self.view_buttons = []
        for text, value in (("目前盤面與路徑", "path"), ("轉珠完成畫面", "final")):
            button = ttk.Radiobutton(view_bar, text=text, value=value, variable=self.view,
                                     command=self.redraw, state="disabled")
            button.pack(side="left", padx=4)
            self.view_buttons.append(button)
        self.canvas = tk.Canvas(left, width=COLS * self.px, height=ROWS * self.px,
                                bg="#222", highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)
        self.result_label = ttk.Label(left, text="", justify="left", wraplength=COLS * self.px)
        self.result_label.pack(anchor="w", pady=6)

        right = ttk.Frame(root, padding=8)
        right.grid(row=0, column=1, sticky="ns")

        # 按鈕固定在右欄底部,盾牌區在上方
        btns = ttk.Frame(right)
        btns.pack(side="bottom", fill="x", pady=(6, 0))
        row = ttk.Frame(btns)
        row.pack(fill="x")
        ttk.Label(row, text="轉珠秒數").pack(side="left")
        self.seconds_box = ttk.Spinbox(row, from_=2, to=60, increment=0.5, width=5)
        self.seconds_box.pack(side="left", padx=4)
        self.strict_box = ttk.Checkbutton(row, text="盾牌必達")
        self.strict_box.pack(side="left")
        row = ttk.Frame(btns)
        row.pack(fill="x")
        self.diag_box = ttk.Checkbutton(row, text="允許斜轉")
        self.diag_box.pack(side="left")
        ttk.Label(row, text=" 斜步").pack(side="left")
        self.diag_ms_box = ttk.Spinbox(row, from_=40, to=200, increment=5, width=4)
        self.diag_ms_box.pack(side="left", padx=2)
        ttk.Label(row, text="毫秒").pack(side="left")
        self.stack_box = ttk.Checkbutton(row, text="疊珠")
        self.stack_box.pack(side="left", padx=(6, 0))
        row = ttk.Frame(btns)
        row.pack(fill="x", pady=2)
        self.slot_box = ttk.Combobox(row, state="readonly", width=14)
        self.slot_box.pack(side="left")
        self.btn_save = ttk.Button(row, text="儲存", width=5, command=self.save_slot)
        self.btn_load = ttk.Button(row, text="讀取", width=5, command=self.load_slot)
        self.btn_save.pack(side="left", padx=2)
        self.btn_load.pack(side="left")
        top_row = ttk.Frame(btns)
        self.btn_calib = ttk.Button(top_row, text="校準盤面區間", command=self.calibrate)
        self.btn_capture = ttk.Button(btns, text="1. 擷取並辨識", command=self.capture_board)
        self.btn_solve = ttk.Button(btns, text="2. 分析路徑並預覽", command=self.analyze)
        self.btn_run = ttk.Button(btns, text="3. 開始自動轉珠", command=self.start_drag)
        self.btn_reset = ttk.Button(top_row, text="回復預設值", command=self.reset_defaults)
        top_row.pack(fill="x", pady=1)
        self.btn_calib.pack(side="left", expand=True, fill="x")
        self.btn_reset.pack(side="left", expand=True, fill="x")
        image_row = ttk.Frame(btns)
        self.btn_snap = ttk.Button(image_row, text="儲存畫面圖片", command=self.save_snapshot)
        self.btn_open = ttk.Button(image_row, text="讀取圖片", command=self.open_image)
        self.btn_snap.pack(side="left", expand=True, fill="x")
        self.btn_open.pack(side="left", expand=True, fill="x")
        for b in (self.btn_capture, image_row, self.btn_solve, self.btn_run):
            b.pack(fill="x", pady=1)
        extra = ttk.Frame(btns)
        extra.pack(fill="x")
        ttk.Button(extra, text="清除拼圖格", command=self.clear_puzzle).pack(side="left", expand=True, fill="x")
        ttk.Button(extra, text="清除起終點", command=self.clear_marks).pack(side="left", expand=True, fill="x")
        ttk.Button(extra, text="清除學習樣本", command=self.clear_samples).pack(side="left", expand=True, fill="x")
        self._build_shields(right)
        self.seconds_box.config(textvariable=self.vars["seconds"])
        self.strict_box.config(variable=self.vars["strict"])
        self.diag_box.config(variable=self.vars["diagonal"])
        self.stack_box.config(variable=self.vars["stack"])
        self.diag_ms_box.config(textvariable=self.vars["diag_ms"])
        self.refresh_slots(0)

        self.status = tk.StringVar()
        ttk.Label(root, textvariable=self.status, relief="sunken", anchor="w",
                  padding=4).grid(row=1, column=0, columnspan=2, sticky="ew")

    def _build_shields(self, parent):
        v = self.vars = {
            "combo_mode": tk.StringVar(value="max"), "combo_exact": tk.StringVar(value="5"),
            "count_op": tk.StringVar(value="不限"), "count_n": tk.StringVar(value="15"),
            "enh_five": tk.BooleanVar(),
            "shape1": tk.StringVar(value="無"), "shape2": tk.StringVar(value="無"),
            "elem1": tk.StringVar(value="任意"), "elem2": tk.StringVar(value="任意"),
            "shape_exact": tk.BooleanVar(), "puzzle": tk.BooleanVar(),
            "puzzle_same": tk.BooleanVar(), "puzzle_group": tk.BooleanVar(),
            "role": tk.StringVar(value="無"), "role_elem": tk.StringVar(value="水"),
            "role_clear": tk.BooleanVar(value=True), "avoid": tk.BooleanVar(value=True),
            "strict": tk.BooleanVar(),
            "diagonal": tk.BooleanVar(), "diag_ms": tk.StringVar(value="75"),
            "stack": tk.BooleanVar(),
            **{f"keep_{kind}": tk.BooleanVar() for kind in solver.KIND_NAMES},
            "seconds": tk.StringVar(value="4.5"),
        }
        book = ttk.Notebook(parent)
        book.pack(fill="x")
        page1, page2 = ttk.Frame(book, padding=2), ttk.Frame(book, padding=2)
        book.add(page1, text="首消盾")
        book.add(page2, text="形狀 / 拼圖 / 角色")
        self.summary = ttk.Label(parent, text="", wraplength=230, justify="left")
        parent = page1
        box = ttk.LabelFrame(parent, text="首消 Combo / 粒數盾", padding=3)
        box.pack(fill="x")
        combo_row, count_row = ttk.Frame(box), ttk.Frame(box)
        combo_row.pack(anchor="w")
        count_row.pack(anchor="w")
        ttk.Label(count_row, text="首消總粒數").pack(side="left")
        ttk.Combobox(count_row, state="readonly", width=5, textvariable=v["count_op"],
                     values=["不限", "至少", "剛好", "至多"]).pack(side="left", padx=3)
        ttk.Spinbox(count_row, from_=3, to=30, width=4,
                    textvariable=v["count_n"]).pack(side="left")
        ttk.Label(count_row, text="粒").pack(side="left")
        ttk.Radiobutton(combo_row, text="高 Combo", value="max", variable=v["combo_mode"]).pack(side="left")
        ttk.Radiobutton(combo_row, text="剛好", value="exact", variable=v["combo_mode"]).pack(side="left")
        ttk.Spinbox(combo_row, from_=0, to=10, width=4, textvariable=v["combo_exact"]).pack(side="left")
        ttk.Label(combo_row, text="C").pack(side="left")

        # 屬性條件:欄=屬性,列=條件
        grid = ttk.LabelFrame(parent, text="首消屬性條件", padding=3)
        grid.pack(fill="x")
        for col, name in enumerate(ELEMENT_NAMES, 1):
            ttk.Label(grid, text=name).grid(row=0, column=col)

        def element_row(row, title):
            ttk.Label(grid, text=title).grid(row=row, column=0, sticky="w")
            flags = [tk.BooleanVar() for _ in ELEMENT_NAMES]
            for col, var in enumerate(flags, 1):
                ttk.Checkbutton(grid, variable=var).grid(row=row, column=col)
            return flags

        self.require_vars = element_row(1, "兼消(需消到)")
        self.clear_vars = element_row(2, "全消(剩 0)")
        self.forbid_vars = element_row(3, "禁消(不可首消)")
        self.enh_vars = element_row(4, "消到強化珠")
        ttk.Checkbutton(grid, text="五色強化", variable=v["enh_five"]).grid(
            row=5, column=0, columnspan=4, sticky="w")

        box = ttk.LabelFrame(parent, text="保留不消(整類)", padding=3)
        box.pack(fill="x")
        for n, (kind, name) in enumerate(solver.KIND_NAMES.items()):
            ttk.Checkbutton(box, text=name, variable=v[f"keep_{kind}"]).grid(
                row=n // 2, column=n % 2, sticky="w", padx=4)

        parent = page2
        box = ttk.LabelFrame(parent, text="形狀盾(可選 1 或 2 組)", padding=3)
        box.pack(fill="x")
        for number in (1, 2):
            row = ttk.Frame(box)
            row.pack(anchor="w")
            ttk.Label(row, text=f"第{number}組").pack(side="left")
            ttk.Combobox(row, state="readonly", width=7, textvariable=v[f"shape{number}"],
                         values=SHAPE_CHOICES).pack(side="left", padx=2)
            ttk.Combobox(row, state="readonly", width=5, textvariable=v[f"elem{number}"],
                         values=["任意"] + ELEMENT_NAMES).pack(side="left")
        ttk.Checkbutton(box, text="須剛好該形狀(不可多連)",
                        variable=v["shape_exact"]).pack(anchor="w")

        box = ttk.LabelFrame(parent, text="純拼圖盾(先在盤面標記格子)", padding=3)
        box.pack(fill="x")
        ttk.Checkbutton(box, text="啟用:標記格須首消", variable=v["puzzle"]).pack(anchor="w")
        ttk.Checkbutton(box, text="限制同屬性", variable=v["puzzle_same"]).pack(anchor="w")
        ttk.Checkbutton(box, text="限制同一組 Combo", variable=v["puzzle_group"]).pack(anchor="w")
        ttk.Checkbutton(parent, text="干擾珠避讓/鎖定(冰凍、風化)",
                        variable=v["avoid"]).pack(anchor="w", pady=2)

        box = ttk.LabelFrame(parent, text="角色珠(停下位置用「終點」指定)", padding=3)
        box.pack(fill="x")
        row = ttk.Frame(box)
        row.pack(anchor="w")
        ttk.Combobox(row, state="readonly", width=7, textvariable=v["role"],
                     values=ROLE_CHOICES).pack(side="left")
        ttk.Label(row, text=" 屬性").pack(side="left")
        ttk.Combobox(row, state="readonly", width=4, textvariable=v["role_elem"],
                     values=ELEMENT_NAMES).pack(side="left")
        ttk.Checkbutton(box, text="角色珠須首消", variable=v["role_clear"]).pack(anchor="w")
        ttk.Button(box, text="校準角色位置", command=self.calibrate_team).pack(anchor="w")

        self.summary.pack(anchor="w", pady=2)
        self.flag_vars = self.require_vars + self.clear_vars + self.forbid_vars + self.enh_vars
        self.defaults = {key: var.get() for key, var in v.items()}
        for var in list(v.values()) + self.flag_vars:
            var.trace_add("write", lambda *_: self.invalidate())
        self.vars["seconds"].set(f'{self.cfg["drag_time_limit_s"]:g}')
        self.vars["diag_ms"].set(f'{self.cfg["diagonal_move_ms"]:g}')

    def read_goals(self):
        v = self.vars
        try:
            exact = int(v["combo_exact"].get())
        except ValueError:
            exact = -1
        if not 0 <= exact <= 10:
            raise ValueError("Combo 數請輸入 0~10 的整數。")

        def picked(flags):
            return {i for i, f in enumerate(flags) if f.get()}

        count_op = {"不限": "", "至少": ">=", "剛好": "==", "至多": "<="}[v["count_op"].get()]
        count_n = 0
        if count_op:
            try:
                count_n = int(v["count_n"].get())
            except ValueError:
                count_n = -1
            if not 0 <= count_n <= 30:
                raise ValueError("首消粒數請輸入 0~30 的整數。")

        shapes = tuple(
            (SHAPE_KEYS[v[f"shape{n}"].get()],
             ELEMENT_NAMES.index(v[f"elem{n}"].get()) if v[f"elem{n}"].get() in ELEMENT_NAMES else -1)
            for n in (1, 2) if v[f"shape{n}"].get() in SHAPE_KEYS)
        role = v["role"].get()
        diagonal = v["diagonal"].get()
        cost = 1.0
        if diagonal:
            pause = self.cfg["cell_pause_ms"]
            cost = (self.read_diag_ms() + pause) / (self.cfg["cell_move_ms"] + pause)
        return solver.Goals(
            combo_mode=v["combo_mode"].get(), combo_exact=exact,
            require_elements=picked(self.require_vars), clear_elements=picked(self.clear_vars),
            enhanced_elements=picked(self.enh_vars), forbid_elements=picked(self.forbid_vars),
            enhanced_five=v["enh_five"].get(), shapes=shapes, shape_exact=v["shape_exact"].get(),
            start_cell=self.marks["start"], end_cell=self.marks["end"],
            count_op=count_op, count_n=count_n,
            role_col=ROLE_CHOICES.index(role) - 1 if role in ROLE_CHOICES else -1,
            role_element=ELEMENT_NAMES.index(v["role_elem"].get()),
            role_clear=v["role_clear"].get(),
            puzzle=v["puzzle"].get(), puzzle_same_element=v["puzzle_same"].get(),
            puzzle_single_group=v["puzzle_group"].get(), avoid_interference=v["avoid"].get(),
            keep_kinds={kind for kind in solver.KIND_NAMES if v[f"keep_{kind}"].get()},
            diagonal=diagonal, diag_cost=cost, stack=v["stack"].get())

    def read_diag_ms(self):
        try:
            value = float(self.vars["diag_ms"].get())
        except ValueError:
            value = 0
        if not 40 <= value <= 200:
            raise ValueError("斜步時間請輸入 40~200 毫秒。")
        return value

    def read_seconds(self):
        try:
            seconds = float(self.vars["seconds"].get())
        except ValueError:
            seconds = 0
        if not 2 <= seconds <= 60:
            raise ValueError("轉珠秒數請輸入 2~60。")
        return seconds

    def update_summary(self):
        """列出已啟用的條件,避免在另一個分頁的設定被忘記。"""
        v = self.vars
        on = ["必達"] if v["strict"].get() else []
        if v["diagonal"].get():
            on.append("斜轉")
        if v["stack"].get():
            on.append("疊珠")
        if v["combo_mode"].get() == "exact":
            on.append("剛好C")
        if v["count_op"].get() != "不限":
            on.append("粒數")
        for title, flags in (("兼消", self.require_vars), ("全消", self.clear_vars),
                             ("禁消", self.forbid_vars), ("強化", self.enh_vars)):
            if any(f.get() for f in flags):
                on.append(title)
        if v["enh_five"].get():
            on.append("五色強化")
        on += [v[f"shape{n}"].get() for n in (1, 2) if v[f"shape{n}"].get() != "無"]
        if any(v[f"keep_{kind}"].get() for kind in solver.KIND_NAMES):
            on.append("保留")
        if v["puzzle"].get():
            on.append("拼圖")
        if v["role"].get() != "無":
            on.append("角色珠")
        if self.marks["start"] >= 0:
            on.append("起點")
        if self.marks["end"] >= 0:
            on.append("終點")
        self.summary.config(text="已啟用:" + ("、".join(on) or "無"))

    # ------------------------------------------------------------ 設定槽
    def refresh_slots(self, current):
        names = [f"{i + 1:02d} {s['name'] if s else '(空)'}" for i, s in enumerate(self.slots)]
        self.slot_box.config(values=names)
        self.slot_box.current(current)

    def save_slot(self):
        index = self.slot_box.current()
        old = self.slots[index]
        name = simpledialog.askstring("儲存設定", f"第 {index + 1} 組的名稱:", parent=self.root,
                                      initialvalue=old["name"] if old else f"設定{index + 1}")
        if not name or not name.strip():
            return
        if old and not messagebox.askyesno("覆蓋", f"要覆蓋「{old['name']}」嗎?"):
            return
        slots = list(self.slots)
        slots[index] = {
            "name": name.strip()[:20],
            "vars": {key: var.get() for key, var in self.vars.items()},
            "flags": [var.get() for var in self.flag_vars],
            "marks": dict(self.marks),
            "puzzle": sorted(self.puzzle_cells),
        }
        try:
            presets.save_all(slots)
        except OSError as e:
            messagebox.showwarning("無法儲存", f"presets.json 寫入失敗:{e}")
            return
        self.slots = slots
        self.refresh_slots(index)
        self.set_status(f"已儲存到第 {index + 1} 組")

    def load_slot(self):
        index = self.slot_box.current()
        item = self.slots[index]
        if not item:
            messagebox.showinfo("空的設定", "這一組還沒有儲存任何設定。")
            return
        self.reset_defaults()
        saved = item.get("vars", {})
        for key, var in self.vars.items():
            # 型別不符的欄位略過,保持預設
            if key in saved and isinstance(saved[key], type(self.defaults[key])):
                var.set(saved[key])
        flags = item.get("flags", [])
        if len(flags) == len(self.flag_vars):
            for var, value in zip(self.flag_vars, flags):
                var.set(bool(value))
        for key in self.marks:
            value = item.get("marks", {}).get(key, -1)
            self.marks[key] = value if isinstance(value, int) and -1 <= value < CELLS else -1
        self.puzzle_cells = {i for i in item.get("puzzle", []) if i in range(CELLS)}
        for i, cell in enumerate(self.cells or []):
            cell.puzzle = i in self.puzzle_cells
        self.invalidate()
        self.redraw()
        self.set_status(f"已讀取第 {index + 1} 組「{item['name']}」")

    # ------------------------------------------------------------ 狀態
    def set_status(self, text):
        self.status.set(f"狀態:{text}    |    急停熱鍵:F12")

    def low_cells(self):
        if not self.cells:
            return []
        th = self.cfg["confidence_threshold"]
        return [i for i, c in enumerate(self.cells) if c.needs_fix(th)]

    def invalidate(self):
        """盤面或條件變更後,舊路徑作廢。"""
        self.revision += 1
        self.update_summary()
        if self.solution:
            self.solution = None
            self.result_label.config(text="條件或盤面已變更,請重新分析。")
            self.redraw()
        self.refresh_buttons()

    def blocked_by_strict(self):
        return bool(self.vars["strict"].get()) and not solver.all_passed(self.solution)

    def refresh_buttons(self):
        def state(on):
            return "normal" if on and not self.busy else "disabled"
        self.btn_reset.config(state=state(True))
        self.btn_save.config(state=state(True))
        self.btn_load.config(state=state(True))
        self.btn_calib.config(state=state(True))
        self.btn_capture.config(state=state(True))
        self.btn_snap.config(state=state(True))
        self.btn_open.config(state=state(True))
        # 尚未擷取時保持可按,點擊後以提示窗說明;有低信心格時停用
        self.btn_solve.config(state=state(not self.low_cells()))
        self.btn_run.config(state=state(self.solution is not None and not self.blocked_by_strict()))
        for button in self.view_buttons:
            button.config(state="normal" if self.solution else "disabled")
        if not self.solution:
            self.view.set("path")

    def on_tk_error(self, exc_type, exc, tb):
        logging.error("介面錯誤", exc_info=(exc_type, exc, tb))
        self.busy = False
        self.refresh_buttons()
        messagebox.showerror("發生錯誤", f"{exc}\n\n詳情請見 tos_solver.log")

    def emergency_stop(self):
        """由熱鍵執行緒呼叫,不可直接操作 Tk。"""
        if self.dragger:
            self.dragger.emergency_stop()
        else:
            self.stop_event.set()
        self.events.put(("stopped", None))

    def on_close(self):
        self.emergency_stop()
        self.root.destroy()

    def run_worker(self, kind, func):
        def target():
            try:
                self.events.put((kind, func()))
            except Exception as e:  # 背景執行緒的例外一律回報給 GUI
                logging.exception("背景工作失敗")
                self.events.put(("error", str(e)))
        self.busy = True
        self.refresh_buttons()
        threading.Thread(target=target, daemon=True).start()

    def poll_events(self):
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == "stopped":
                    self.set_status("已急停")
                    continue
                self.busy = False
                if kind == "error":
                    self.set_status("發生錯誤")
                    messagebox.showwarning("提示", data)
                elif kind == "solved":
                    self.on_solved(data)
                elif kind == "dragged":
                    self.reset_board()  # 盤面已改變,必須重新擷取
                    self.set_status("轉珠完成" if data else "已急停,轉珠中止")
                self.refresh_buttons()
        except queue.Empty:
            pass
        finally:
            self.root.after(50, self.poll_events)

    def reset_board(self):
        self.cells = self.cell_images = self.board_img = self.solution = None
        self.result_label.config(text="")
        self.redraw()
        self.refresh_buttons()

    # ------------------------------------------------------------ 校準 / 擷取
    def calibrate(self):
        try:
            _, _, img = capture.grab_client(self.cfg["window_titles"])
        except capture.CaptureError as e:
            messagebox.showwarning("無法校準", str(e))
            return
        h, w = img.shape[:2]
        scale = min(1.0, (self.root.winfo_screenheight() - 160) / h,
                    (self.root.winfo_screenwidth() - 80) / w)
        view = cv2.resize(img, (int(w * scale), int(h * scale)))
        top = tk.Toplevel(self.root)
        top.title("拖曳框選 5×6 盤面(左上角 → 右下角),Esc 取消")
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
        cv = tk.Canvas(top, width=view.shape[1], height=view.shape[0], cursor="crosshair")
        cv.pack()
        cv.create_image(0, 0, anchor="nw", image=photo)
        cv.image = photo
        start = {}

        def clamp(e):
            return (min(max(e.x, 0), view.shape[1]), min(max(e.y, 0), view.shape[0]))

        def press(e):
            start["p"] = clamp(e)

        def drag(e):
            if "p" not in start:
                return
            cv.delete("sel")
            (x0, y0), (x1, y1) = start["p"], clamp(e)
            cv.create_rectangle(x0, y0, x1, y1, outline="#0f0", width=2, tags="sel")
            for c in range(1, COLS):
                x = x0 + (x1 - x0) * c / COLS
                cv.create_line(x, y0, x, y1, fill="#0f0", tags="sel")
            for r in range(1, ROWS):
                y = y0 + (y1 - y0) * r / ROWS
                cv.create_line(x0, y, x1, y, fill="#0f0", tags="sel")

        def release(e):
            if "p" not in start:
                return
            (x0, y0), (x1, y1) = start.pop("p"), clamp(e)
            x0, x1 = sorted((x0, x1))
            y0, y1 = sorted((y0, y1))
            bw, bh = x1 - x0, y1 - y0
            if bw < 120 or bh < 100 or not 0.9 < (bw / COLS) / (bh / ROWS) < 1.1:
                messagebox.showwarning("框選不正確", "每格應接近正方形(整體約 6:5),請重新框選。",
                                       parent=top)
                return
            if not messagebox.askyesno("確認", "格線是否對齊珠子?按「是」儲存。", parent=top):
                return
            self.cfg["board_roi"] = [x0 / view.shape[1], y0 / view.shape[0],
                                     bw / view.shape[1], bh / view.shape[0]]
            saved = True
            try:
                config.save_config(self.cfg)
            except OSError as err:
                saved = False
                messagebox.showwarning("無法儲存", f"config.json 寫入失敗:{err}\n"
                                       "本次仍可使用;請把 EXE 移到可寫入的資料夾。", parent=top)
            top.destroy()
            self.reset_board()
            self.set_status("校準完成" if saved else "校準完成(未儲存)")

        cv.bind("<ButtonPress-1>", press)
        cv.bind("<B1-Motion>", drag)
        cv.bind("<ButtonRelease-1>", release)
        top.bind("<Escape>", lambda _: top.destroy())
        top.lift()
        top.focus_force()
        top.grab_set()

    def calibrate_team(self):
        """點一下隊伍欄任一角色圖示的中心,記下高度。"""
        try:
            _, _, img = capture.grab_client(self.cfg["window_titles"])
        except capture.CaptureError as e:
            messagebox.showwarning("無法校準", str(e))
            return
        h, w = img.shape[:2]
        scale = min(1.0, (self.root.winfo_screenheight() - 160) / h,
                    (self.root.winfo_screenwidth() - 80) / w)
        view = cv2.resize(img, (int(w * scale), int(h * scale)))
        top = tk.Toplevel(self.root)
        top.title("點一下任一角色圖示的中心,Esc 取消")
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
        cv = tk.Canvas(top, width=view.shape[1], height=view.shape[0], cursor="crosshair")
        cv.pack()
        cv.create_image(0, 0, anchor="nw", image=photo)
        cv.image = photo

        def click(e):
            self.cfg["team_row_ratio"] = min(max(e.y / view.shape[0], 0.0), 1.0)
            try:
                config.save_config(self.cfg)
            except OSError as err:
                messagebox.showwarning("無法儲存", f"config.json 寫入失敗:{err}", parent=top)
            top.destroy()
            self.set_status("角色位置校準完成")

        cv.bind("<Button-1>", click)
        top.bind("<Escape>", lambda _: top.destroy())
        top.lift()
        top.focus_force()
        top.grab_set()

    def _grab_board(self):
        hwnd, rect, _ = capture.grab_client(self.cfg["window_titles"])
        area = capture.board_rect(rect, self.cfg["board_roi"])
        self.client_area = rect
        return hwnd, area, capture.grab(*area)

    def capture_board(self):
        if not self.cfg["board_roi"]:
            messagebox.showinfo("尚未校準", "請先按「校準盤面區間」框選盤面。")
            return
        try:
            _, _, img = self._grab_board()
        except capture.CaptureError as e:
            messagebox.showwarning("擷取失敗", str(e))
            return
        finally:
            self.root.lift()
        self.load_board(img)

    def save_snapshot(self):
        """只把目前盤面存成圖片,不影響正在編輯的內容。"""
        if not self.cfg["board_roi"]:
            messagebox.showinfo("尚未校準", "請先按「校準盤面區間」框選盤面。")
            return
        try:
            _, _, img = self._grab_board()
            os.makedirs(config.CAPTURE_DIR, exist_ok=True)
            name = time.strftime("board_%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1000:03d}.png"
            vision.save_image(os.path.join(config.CAPTURE_DIR, name), img)
        except capture.CaptureError as e:
            messagebox.showwarning("擷取失敗", str(e))
            return
        except OSError as e:
            messagebox.showwarning("無法儲存", f"圖片寫入失敗:{e}")
            return
        finally:
            self.root.lift()
        self.set_status(f"已儲存 captures/{name}")

    def open_image(self):
        folder = config.CAPTURE_DIR if os.path.isdir(config.CAPTURE_DIR) else config.app_dir()
        path = filedialog.askopenfilename(
            parent=self.root, title="讀取盤面圖片", initialdir=folder,
            filetypes=[("圖片", "*.png *.jpg *.jpeg *.bmp"), ("所有檔案", "*.*")])
        if not path:
            return
        try:
            img = vision.read_board_image(path, self.cfg["board_roi"])
        except ValueError as e:
            messagebox.showwarning("無法使用這張圖片", str(e))
            return
        self.load_board(img, from_file=True)

    def load_board(self, img, from_file=False):
        self.from_file = from_file
        cells, images = vision.recognize(img, self.cfg, self.store)
        for i, cell in enumerate(cells):
            cell.puzzle = i in self.puzzle_cells
        self.board_img, self.cells, self.cell_images = img, cells, images
        self.solution = None
        self.result_label.config(text="")
        self.redraw()
        self.refresh_buttons()
        low = self.low_cells()
        if low:
            self.set_status(f"信心度過低待修正({len(low)} 格)")
            messagebox.showwarning(
                "需要手動修正", f"有 {len(low)} 格辨識信心度不足(紅框)。\n"
                "請選「修正屬性」與屬性後逐格點選,完成前無法分析路徑。")
        else:
            self.set_status("辨識完成")

    # ------------------------------------------------------------ 編輯
    def on_click(self, event):
        if not self.cells:
            messagebox.showinfo("尚未擷取", "請先按「1. 擷取並辨識」。")
            return
        if self.busy:
            return
        if self.showing_final():
            self.set_status("完成畫面僅供預覽,請切回「目前盤面與路徑」再修改")
            return
        c, r = event.x // self.px, event.y // self.px
        if not (0 <= r < ROWS and 0 <= c < COLS):
            return
        index = r * COLS + c
        cell: Cell = self.cells[index]
        mode = self.mode.get()
        if mode in self.marks:  # 起點/終點各一格,再點一次取消
            self.marks[mode] = -1 if self.marks[mode] == index else index
        elif mode == "element":
            cell.element = self.brush.get()
            cell.confirmed = cell.edited = True
        elif mode == "puzzle":
            cell.puzzle = not cell.puzzle
            self.puzzle_cells ^= {index}
        else:
            # 特殊狀態切換;不會代替「屬性確認」
            setattr(cell, mode, not getattr(cell, mode))
            if mode != "keep":  # 保留是操作意圖,不是外觀,不當學習樣本
                cell.edited = True
        self.invalidate()
        self.redraw()
        low = self.low_cells()
        self.set_status(f"信心度過低待修正({len(low)} 格)" if low else "辨識完成")

    def clear_puzzle(self):
        self.puzzle_cells.clear()
        for cell in self.cells or []:
            cell.puzzle = False
        self.invalidate()
        self.redraw()

    def clear_marks(self):
        self.marks = {"start": -1, "end": -1}
        self.invalidate()
        self.redraw()

    def reset_defaults(self):
        """所有盾牌與標記回到預設;保留校準座標、學習樣本與珠子屬性修正。"""
        for key, value in self.defaults.items():
            self.vars[key].set(value)
        for var in self.flag_vars:
            var.set(False)
        self.marks = {"start": -1, "end": -1}
        self.puzzle_cells.clear()
        for cell in self.cells or []:
            cell.puzzle = cell.electric = cell.keep = False
        self.mode.set("element")
        self.brush.set(0)
        self.invalidate()
        self.redraw()
        self.set_status("已回復預設值")

    def clear_samples(self):
        if messagebox.askyesno("確認", f"刪除全部 {len(self.store.items)} 個學習樣本?"):
            self.store.clear()

    # ------------------------------------------------------------ 分析
    def analyze(self):
        if not self.cells:
            messagebox.showinfo("尚未擷取", "請先按「1. 擷取並辨識」。")
            return
        if self.low_cells():
            messagebox.showwarning("尚未修正", "紅框格子修正完成前不能分析。")
            return
        try:
            goals = self.read_goals()
            seconds = self.read_seconds()
        except ValueError as e:
            messagebox.showwarning("輸入錯誤", str(e))
            return
        # 使用者改過且屬性已確定的格子存成學習樣本,下次自動套用
        try:
            self.store.learn(self.cell_images, self.cells,
                             self.cfg["confidence_threshold"])
        except OSError:
            logging.exception("學習樣本寫入失敗")
        evaluator = solver.Evaluator(self.cells, goals)
        blocked = evaluator.forbidden_marks()
        if blocked:
            messagebox.showwarning("無法分析", "、".join(blocked) + "是不能碰的珠子(電擊/冰凍/風化)。")
            return
        warns = evaluator.warnings()
        strict = self.vars["strict"].get()
        impossible = [w for w in warns if "會被忽略" not in w]
        if strict and impossible:
            messagebox.showwarning("盾牌無法達成", "\n".join(impossible)
                                   + "\n\n請調整條件,或關閉「盾牌必達」。")
            return
        if warns and not messagebox.askyesno(
                "條件可能無法達成", "\n".join(warns) + "\n\n仍要搜尋最接近的路徑嗎?"):
            return
        cfg = self.cfg
        cells = self.cells
        diag_ms = self.read_diag_ms() if goals.diagonal else cfg["diagonal_move_ms"]
        if (seconds, diag_ms) != (cfg["drag_time_limit_s"], cfg["diagonal_move_ms"]):
            cfg["drag_time_limit_s"], cfg["diagonal_move_ms"] = seconds, diag_ms
            try:
                config.save_config(cfg)
            except OSError:
                logging.exception("轉珠設定儲存失敗")
        steps = controller.max_steps_within_time(cfg, goals.role_col >= 0)
        # 路徑越長,給搜尋越多時間
        budget = max(cfg["search_time_limit"],
                     min(45.0, steps * (0.3 if goals.diagonal or goals.stack else 0.2)))
        self.stop_event.clear()
        self.solution = None
        self.redraw()
        longest = "90" if strict else f"{budget:.0f}"
        self.set_status(f"分析路徑中…最多 {steps} 步,最久約 {longest} 秒(F12 中止)")
        revision = self.revision
        self.run_worker("solved", lambda: (revision, goals, solver.solve(
            cells, goals, int(cfg["beam_width"]), steps, budget, self.stop_event, strict)))

    def on_solved(self, result):
        revision, goals, sol = result
        if revision != self.revision:
            self.set_status("分析期間條件已變更,請重新分析")
            return
        if sol is None:
            self.set_status("分析已中止或沒有可走的路徑")
            return
        self.solution = sol
        self.solution_goals = goals
        self.view.set("path")
        self.refresh_buttons()
        lines = [f"預估步數:{sol.steps}    首消 Combo:{sol.combos}    搜尋耗時:{sol.elapsed:.1f} 秒"]
        lines.append("盾牌:" + ("  ".join(f"{'✓' if ok else '✗'} {n}" for n, ok in sol.status) or "未勾選"))
        slants = sum(solver.is_diagonal(a, b) for a, b in zip(sol.path, sol.path[1:]))
        drag = controller.drag_seconds(sol.path, self.cfg, goals.role_col >= 0)
        lines[0] += f"    預估拖曳:{drag:.1f} 秒" + (f"    斜步:{slants}" if slants else "")
        if goals.stack:
            cleared = 0
            board = solver.apply_path(self.cells, sol.path, goals)
            masks = solver.Evaluator(board, solver.Goals()).start_masks
            for _, mask in solver.find_groups(masks):
                cleared |= mask
            line = (f"首消 {sol.combos} C / {solver.popcount(cleared)} 粒 → 含落珠 "
                    f"{sol.total_combos} C / {sol.total_cleared} 粒(不含新掉落的珠子)")
            if sol.kept_lost:
                line += f";注意:落珠時會消掉 {sol.kept_lost} 顆保留珠"
            lines.append(line)
        if goals.role_col >= 0:
            lines.append(f"起手:把第 {goals.role_col + 1} 位角色往下拉進盤面(S 點)")
        self.result_label.config(text="\n".join(lines))
        self.redraw()
        if self.blocked_by_strict():
            self.set_status("盾牌未全部達成,已鎖定開始轉珠")
            messagebox.showwarning(
                "盾牌未全部達成", "找不到全部達成的路徑,畫面顯示的是最接近的結果(僅供預覽)。\n"
                "可以增加轉珠秒數(不超過遊戲時間)、減少條件,或換一版再試。")
        else:
            self.set_status("分析完成,請確認路徑後再按開始")

    # ------------------------------------------------------------ 轉珠
    def start_drag(self):
        sol = self.solution
        if not sol or self.board_img is None:
            messagebox.showinfo("尚無路徑", "請先完成分析。")
            return
        if self.blocked_by_strict():
            messagebox.showwarning("盾牌必達", "有盾牌未達成,不能開始轉珠。")
            return
        if self.dragger is None:
            messagebox.showwarning("不支援", "自動轉珠僅支援 Windows。")
            return
        failed = [n for n, ok in sol.status if not ok]
        if failed and not messagebox.askyesno(
                "有盾牌未達成", "未達成:" + "、".join(failed) + "\n仍要轉珠嗎?"):
            return
        goals = self.solution_goals
        role = goals.role_col >= 0
        if role and self.cfg["team_row_ratio"] is None:
            messagebox.showinfo("尚未校準", "使用角色珠前,請先按「校準角色位置」。")
            return
        reference = self.board_img
        cfg = self.cfg
        if self.from_file:  # 圖片和現在畫面本來就可能不同(問號珠),改由使用者確認
            try:
                _, _, current = self._grab_board()
            except capture.CaptureError as e:
                messagebox.showwarning("擷取失敗", str(e))
                return
            finally:
                self.root.lift()
            differ = [i for i in vision.changed_cells(current, reference, cfg["verify_cell_diff"])
                      if not self.cells[i].question]
            message = "路徑是依讀取的圖片計算的。"
            if differ:
                message += (f"\n目前畫面有 {len(differ)} 格和圖片不同"
                            "(蓋著問號的格子屬正常)。")
            if not messagebox.askyesno("確認盤面", message + "\n\n確定是同一個盤面,開始轉珠?"):
                return
            reference = current  # 之後只檢查確認後畫面有沒有再變
        self.stop_event.clear()

        def job():
            hwnd, area, now = self._grab_board()
            if now.shape != reference.shape:
                raise RuntimeError("模擬器視窗大小已改變,請重新擷取。")
            changed = vision.changed_cells(now, reference, cfg["verify_cell_diff"])
            if len(changed) > cfg["verify_max_changed"]:
                raise RuntimeError("畫面與擷取時不同,請重新擷取並分析。")
            team_y = None
            if role:
                _, top, _, height = self.client_area
                team_y = top + cfg["team_row_ratio"] * height
            points = controller.path_points(sol.path, area, team_y)
            if not capture.is_foreground(hwnd) or \
                    not all(capture.is_on_window(hwnd, x, y) for x, y in points):
                raise RuntimeError("模擬器不在最上層或被其他視窗遮住,請移開後再試。")
            return self.dragger.drag_path(points, cfg)

        self.set_status("轉珠中(按 F12 急停)")
        self.run_worker("dragged", job)

    # ------------------------------------------------------------ 繪圖
    def showing_final(self):
        return self.solution is not None and self.view.get() == "final"

    def redraw(self):
        cv, px = self.canvas, self.px
        cv.delete("all")
        if not self.cells:
            cv.create_text(COLS * px / 2, ROWS * px / 2, fill="white", text="尚未擷取畫面")
            return
        final = self.showing_final()
        board_img, cells = self.board_img, self.cells
        if final:  # 依路徑重排每一格影像與狀態
            order = solver.final_order(self.solution.path)
            goals = self.solution_goals
            images = list(self.cell_images)
            if goals.role_col >= 0:  # 角色珠沒有盤面影像,畫一顆代替
                images[self.solution.path[0]] = self.role_image(goals.role_element)
            board_img = np.vstack([np.hstack([images[order[r * COLS + c]]
                                              for c in range(COLS)]) for r in range(ROWS)])
            cells = solver.apply_path(self.cells, self.solution.path, goals)
        rgb = cv2.cvtColor(board_img, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (COLS * px, ROWS * px))
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        cv.create_image(0, 0, anchor="nw", image=self.photo)
        low = set(self.low_cells())
        for i, cell in enumerate(cells):
            x, y = (i % COLS) * px, (i // COLS) * px
            tags = "".join(t for t, on in (("強", cell.enhanced), ("問", cell.question),
                                           ("凍", cell.frozen), ("風", cell.weathered),
                                           ("電", cell.electric), ("留", cell.keep),
                                           ("圖", cell.puzzle)) if on)
            cv.create_rectangle(x + 2, y + 2, x + 26, y + 22, fill=ELEMENT_COLORS[cell.element],
                                outline="white")
            cv.create_text(x + 14, y + 12, text=NAMES[cell.element], fill="white")
            if tags:
                cv.create_rectangle(x + 2, y + px - 20, x + 6 + 15 * len(tags), y + px - 2,
                                    fill="black")
                cv.create_text(x + 4, y + px - 11, text=tags, fill="#ffeb3b", anchor="w")
            if cell.puzzle:
                cv.create_rectangle(x + 5, y + 5, x + px - 5, y + px - 5,
                                    outline="#00e5ff", width=3, dash=(6, 3))
            for key, text, color in (("start", "起點", "#00e676"), ("end", "終點", "#ff9100")):
                if self.marks[key] == i:
                    inset = 8 if key == "start" else 13  # 同一格時兩框都看得到
                    cv.create_rectangle(x + inset, y + inset, x + px - inset, y + px - inset,
                                        outline=color, width=4)
                    tx = x + px - 20
                    ty = y + 13 if key == "start" else y + px - 13
                    cv.create_rectangle(tx - 18, ty - 10, tx + 18, ty + 10, fill=color, outline="")
                    cv.create_text(tx, ty, text=text, fill="black")
            if i in low:
                cv.create_rectangle(x + 2, y + 2, x + px - 2, y + px - 2, outline="red", width=5)
        if final:
            self.draw_matches(cells)
        elif self.solution:
            self.draw_path(self.solution.path)

    def role_image(self, element):
        size = vision.SIZE
        img = np.full((size, size, 3), 30, np.uint8)
        rgb = ELEMENT_COLORS[element]
        color = tuple(int(rgb[i:i + 2], 16) for i in (5, 3, 1))  # BGR
        cv2.circle(img, (size // 2, size // 2), size // 2 - 4, color, -1)
        cv2.circle(img, (size // 2, size // 2), size // 2 - 4, (255, 255, 255), 3)
        return img

    def draw_matches(self, cells):
        """完成畫面:框出首消的每組 Combo 並編號,其餘格子調暗。"""
        cv, px = self.canvas, self.px
        groups = solver.find_groups(solver.Evaluator(cells, solver.Goals()).start_masks)
        goals = self.solution_goals
        shaped = set(solver.match_shapes(groups, goals.shapes, goals.shape_exact).values())
        cleared = 0
        for _, mask in groups:
            cleared |= mask
        for i in range(CELLS):
            if not cleared >> i & 1:
                x, y = (i % COLS) * px, (i // COLS) * px
                cv.create_rectangle(x, y, x + px, y + px, fill="black", stipple="gray50",
                                    outline="")
        for number, (_, mask) in enumerate(groups, 1):
            members = [i for i in range(CELLS) if mask >> i & 1]
            color = "#ffeb3b" if number - 1 in shaped else "white"  # 形狀盾組用黃框
            for i in members:
                r, c = divmod(i, COLS)
                x, y = c * px + 3, r * px + 3
                x2, y2 = (c + 1) * px - 3, (r + 1) * px - 3
                # 只畫組別外圍的邊
                for outside, line in ((r == 0 or i - COLS not in members, (x, y, x2, y)),
                                      (r == ROWS - 1 or i + COLS not in members, (x, y2, x2, y2)),
                                      (c == 0 or i - 1 not in members, (x, y, x, y2)),
                                      (c == COLS - 1 or i + 1 not in members, (x2, y, x2, y2))):
                    if outside:
                        cv.create_line(*line, fill=color, width=4)
            r, c = divmod(members[0], COLS)
            label = str(number)
            if number - 1 in shaped:
                for name, _ in goals.shapes:
                    if any(p & mask == p for p in solver.SHAPES[name]):
                        label = f"{number} {solver.SHAPE_NAMES[name]}"
                        break
            x, y = (c + 0.5) * px, (r + 0.5) * px
            cv.create_oval(x - 26, y - 14, x + 26, y + 14, fill="black", outline="white", width=2)
            cv.create_text(x, y, text=label, fill="white", font=("Arial", 12, "bold"))

    def draw_path(self, path):
        """綠→紅漸層路徑;重複經過的格子稍微錯開。"""
        px = self.px
        visits, pts = {}, []
        for i in path:
            n = visits.get(i, 0)
            visits[i] = n + 1
            off = ((n % 5) - 2) * 7 if n else 0
            pts.append(((i % COLS + 0.5) * px + off, (i // COLS + 0.5) * px + off))
        total = max(len(pts) - 2, 1)
        for k, (a, b) in enumerate(zip(pts, pts[1:])):
            t = k / total
            color = f"#{int(255 * t):02x}{int(230 * (1 - t)):02x}50"
            self.canvas.create_line(*a, *b, fill="black", width=7, capstyle="round")
            self.canvas.create_line(*a, *b, fill=color, width=4, capstyle="round",
                                    arrow="last", arrowshape=(10, 12, 5))
        for (x, y), label, color in ((pts[0], "S", "#00c853"), (pts[-1], "E", "#d50000")):
            self.canvas.create_oval(x - 13, y - 13, x + 13, y + 13, fill=color,
                                    outline="white", width=2)
            self.canvas.create_text(x, y, text=label, fill="white", font=("Arial", 12, "bold"))
