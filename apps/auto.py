import argparse
import math
import os
import random
import tkinter as tk
from uju_chess.ai.encode import options
from uju_chess.ai.heuristic import Heuristic
from uju_chess.config import load
from uju_chess.rules import ACTIONS, BLACK, WHITE
from uju_chess.ui import COLORS, DARK, GRAY, LIGHT, TILE, AutoBoard, font, window

HINT = "#00bfff"
LEVELS = "Very Easy", "Easy", "Normal", "Hard", "Very Hard"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play with each side by a human, a human with AI hints, or the AI, whose "
                                     "logits mix Heuristic() (strength 0) and a checkpoint's Agent (1)")
    parser.add_argument("checkpoint", nargs="?", default="models/best.pt")
    parser.add_argument("--beta", type=float, default=8)
    parser.add_argument("--lam", type=float, default=0.9)
    parser.add_argument("--explore", type=int, default=20, help="turns sampled before playing the argmax")
    args = parser.parse_args()
    ais = [Heuristic()]
    if os.path.exists(args.checkpoint):
        from uju_chess.ai.agent import Agent
        ais.append(Agent(args.checkpoint, args.beta, args.lam))

    def probs(board):
        opts, s = options(board), strength[board.turn_player].get()
        logits = [0.0] * len(opts)
        for w, ai in zip((1 - s, s), ais):
            if w:
                logits = [l + w * float(x) for l, x in zip(logits, ai.logits(board, opts))]
        top = max(logits)
        e = [math.exp(l - top) for l in logits]
        z = sum(e)
        return opts, [x / z for x in e]

    def policy(board):
        opts, p = probs(board)
        return random.choices(opts, p)[0] if board.turn < args.explore else opts[p.index(max(p))]

    def tint(color, p):
        return "#" + "".join(f"{int(a + (b - a) * p ** 0.5) >> 8:02x}" for a, b in zip(root.winfo_rgb(color), root.winfo_rgb(HINT)))

    def update(*_):
        before = board.control_players
        board.control_players = tuple(p for p in (WHITE, BLACK) if mode[p].get() != "AI")
        if board.turn_player in board.control_players:
            board.schedule()
        elif board.turn_player in before:
            board.schedule(board.autoplay)
        for p in (WHITE, BLACK):
            scales[p].config(state="normal" if len(ais) > 1 and mode[p].get() != "Human" else "disabled")
            s = strength[p].get()
            values[p].config(text=f"{s:.2f} ({LEVELS[min(round(s * 20) // 4, 4)]})")
        board.refresh()

    class Auto(AutoBoard):
        def __init__(self, *a):
            self.tints = {}
            super().__init__(*a)

        def draw_cell(self, key, x, y, color):
            cell = super().draw_cell(key, x, y, color)
            self.tints[key] = self.canvas.create_rectangle(x * TILE, y * TILE, (x + 1) * TILE, (y + 1) * TILE, width=0,
                                                           fill=color, state="disabled"), color
            self.canvas.tag_lower(self.tints[key][0], cell[0])
            return cell

        def refresh(self):
            super().refresh()
            p = dict(zip(*probs(self))) if self.winner is None and mode[self.turn_player].get() == "Hint" else {}
            targets = self.targets()
            for key, (item, color) in self.tints.items():
                t = targets.get(key)
                x = sum(v for a, v in p.items() if a and (a[:2] == key if t == "select" else a[:2] == self.selected and (
                    a[2] == t if t != "product" else getattr(ACTIONS[a[2]], "product", None) is key))) if t is not None else 0
                self.canvas.itemconfig(item, fill=tint(color, x))
            self.canvas.itemconfig(self.turn_bg, outline=tint(GRAY, p.get(None, 0)), width=2 + 4 * p.get(None, 0) ** 0.5)

        def autoplay(self):
            if self.winner is None and self.turn_player not in self.control_players:
                super().autoplay()

    root, canvas = window("Uju Chess auto")
    mode, strength = [tk.StringVar(value="Human") for _ in range(2)], [tk.DoubleVar(value=len(ais) - 1) for _ in range(2)]
    bar, scales, values = tk.Frame(root, padx=10, pady=8), [], []
    bar.pack(fill="x")
    for p, name in ((WHITE, "White"), (BLACK, "Black")):
        tk.Label(bar, width=2, bg=COLORS[p], relief="solid", bd=1).grid(row=p, column=0, padx=(0, 6), pady=3)
        tk.Label(bar, text=name, font=font(0.5, "bold"), fg=DARK, width=6, anchor="w").grid(row=p, column=1)
        for i, m in enumerate(("Human", "Hint", "AI")):
            tk.Radiobutton(bar, text=m, value=m, variable=mode[p], command=update, indicatoron=0, width=7, font=font(0.4, "bold"),
                           bg="#c4c4c4", selectcolor=LIGHT, relief="flat", offrelief="flat", bd=0, pady=4).grid(row=p, column=2 + i, padx=1)
        scales.append(tk.Scale(bar, variable=strength[p], from_=0, to=1, resolution=0.05, orient="horizontal", length=180,
                               showvalue=0, troughcolor="#c4c4c4", bg=DARK, activebackground=DARK, sliderlength=16, width=12,
                               sliderrelief="flat", bd=0, highlightthickness=0, command=update))
        scales[p].grid(row=p, column=5, padx=(16, 6))
        values.append(tk.Label(bar, font=font(0.4, "bold"), fg=DARK, width=16, anchor="w"))
        values[p].grid(row=p, column=6)
    board = Auto(canvas, load(), policy, (WHITE, BLACK))
    update()
    root.mainloop()
