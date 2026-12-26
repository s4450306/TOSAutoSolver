"""程式進入點。"""
import logging
import sys
import tkinter as tk
from tkinter import messagebox

import capture
import config


def main():
    try:
        logging.basicConfig(filename=config.LOG_PATH, encoding="utf-8", level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(message)s")
    except OSError:
        logging.basicConfig(level=logging.INFO)  # 資料夾唯讀時仍可啟動
    capture.set_dpi_aware()
    root = tk.Tk()
    try:
        from gui import App
        App(root)
    except Exception as e:
        logging.exception("啟動失敗")
        messagebox.showerror("啟動失敗", str(e))
        sys.exit(1)
    root.mainloop()


if __name__ == "__main__":
    main()
