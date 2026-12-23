import tkinter as tk
from uju_chess.rules import (ACTIONS, BLACK, DRAW_TURNS, FILES, NEUTRAL, PLAYER_NAMES, RANKS, SIZE, WHITE, Board,
                             Bishop, General, Harvest, Knight, Move, Pawn, Produce, Promote, Queen, Rook)

TILE, PIECE, FONT = 50, 30, 0.8
EDGE = (TILE - PIECE) // 2
OFFSET = 2  # board's left edge, in tiles
LIGHT, DARK = "#8f9f7f", "#6f7f5f"
COLORS = ["white", "black", "#7f0000"]  # by player
GRAY = "gray"
ACTED_COLORS = ["#ff9fff", "#3f003f"]
ACT, END_TURN, UNDO, REDO = range(4)
AUTO_DELAY = 500  # ms between AI commands
PALETTE = {Harvest: (9.5, 0), General: (9.5, 1), Pawn: (10.5, 0), Bishop: (10.5, 1), Knight: (10.5, 2), Rook: (10.5, 3), Queen: (10.5, 4)}


def window(title):
    root = tk.Tk()
    root.title(title)
    canvas = tk.Canvas(root, width=700, height=380)
    canvas.pack()
    return root, canvas


def font(scale, *style):
    return ("Arial", int(scale * PIECE * FONT), *style)


class UIBoard(Board):
    def __init__(self, canvas, cfg, control_players=(WHITE, BLACK)):
        super().__init__(cfg)
        self.canvas = canvas
        self.control_players = control_players
        self.selected = self.product = None
        self.history, self.futures = [self.fork()], []
        self.draw()
        self.refresh()

    @property
    def actor(self):
        """The player who may command now: the winner once decided."""
        return self.turn_player if self.winner in (None, NEUTRAL) else self.winner

    def draw(self):
        c = self.canvas
        self.cells = {}  # click key -> (edge, symbol, label)
        for f in range(SIZE):
            for r in range(SIZE):
                self.cells[f, r] = self.draw_cell((f, r), f + OFFSET, r, LIGHT if (f + r) % 2 == 0 else DARK)
            c.create_text((f + OFFSET + 0.5) * TILE, SIZE * TILE, anchor="n", text=FILES[f], font=font(0.5, "bold"), fill=DARK)
            c.create_text(OFFSET * TILE, (f + 0.5) * TILE, anchor="e", text=RANKS[f], font=font(0.5, "bold"), fill=DARK)
        for key, (x, y) in PALETTE.items():
            self.cells[key] = edge, symbol, label = self.draw_cell(key, x, y, c["background"])
            c.itemconfig(symbol, text="◆" if key is Harvest else key.symbol, fill=GRAY)
            if key is not Harvest:
                c.itemconfig(label, text=f"{key.cost}◆", fill="blue" if key in General.products else "red")  # red: by promotion

        xy = (EDGE, 3 * TILE + EDGE, 1.5 * TILE - EDGE, 4 * TILE - EDGE)
        self.turn_bg = c.create_rectangle(*xy, width=2, outline="gray")
        self.turn_text = c.create_text((xy[0] + xy[2]) / 2, (xy[1] + xy[3]) / 2, font=font(0.5, "bold"), state="disabled")
        c.tag_bind(self.turn_bg, "<Button-1>", lambda e: self.on_turn())
        self.ap_text = c.create_text(0.75 * TILE, 2.75 * TILE, font=font(0.5, "bold"), fill=DARK)
        self.draw_text = c.create_text(0.75 * TILE, 2.25 * TILE, font=font(0.4, "bold"))
        for x, text, handler in [(0.5, "↺", self.on_undo), (1.0, "↻", self.on_redo)]:
            button = c.create_text(x * TILE, 4.5 * TILE - EDGE, text=text, font=font(1, "bold"), fill=DARK)
            c.tag_bind(button, "<Button-1>", lambda e, h=handler: h())

        self.mineral_texts = []
        for x, y, color in [(SIZE + OFFSET, 5.5, "#00009f"), (0.5, 0, "#5f5fff")]:
            xy = (x * TILE + EDGE, y * TILE + EDGE, (x + 1) * TILE - EDGE, (y + 1) * TILE - EDGE)
            c.create_rectangle(*xy, fill=color, width=0)
            cx, cy = (xy[0] + xy[2]) / 2, (xy[1] + xy[3]) / 2
            self.mineral_texts.append((
                c.create_text(cx, cy, font=font(0.5, "bold"), state="disabled"),
                c.create_text(cx, cy + 0.5 * TILE, font=font(0.4, "bold"), fill="blue", state="disabled"),
            ))

    def draw_cell(self, key, x, y, color):
        c = self.canvas
        xy = (x * TILE, y * TILE, (x + 1) * TILE, (y + 1) * TILE)
        bg = c.create_rectangle(*xy, fill=color, width=0)
        c.tag_bind(bg, "<Button-1>", lambda e: self.on_click(key))
        edge = c.create_rectangle(xy[0] + EDGE // 2, xy[1] + EDGE // 2, xy[2] - EDGE // 2, xy[3] - EDGE // 2, width=EDGE, state="hidden")
        symbol = c.create_text(xy[0] + TILE // 2, xy[1] + TILE // 2, font=font(1), state="disabled")
        label = c.create_text(*xy[2:], anchor="se", font=("Arial", int(EDGE * FONT), "bold"), state="disabled")
        return edge, symbol, label

    def targets(self):
        """Clickable keys: "select" (piece), "product" (palette) or an action id."""
        if self.turn_player not in self.control_players:
            return {}
        if self.selected is None:
            return {(f, r): "select" for f, r, _ in self.legal()}
        f, r = self.selected
        piece, targets = self.pieces[f][r], {}
        for i in self.action_ids(f, r):
            a = ACTIONS[i]
            if isinstance(a, Produce):
                if self.product is None:
                    targets[a.product] = "product"
                elif self.product is a.product:
                    targets[a.target(f, r, piece)] = i
            elif self.product is None:
                targets[a.target(f, r, piece) if isinstance(a, Move) else a.promotion if isinstance(a, Promote) else Harvest] = i
        return targets

    def refresh(self):
        c = self.canvas
        targets = self.targets()
        for key, (edge, symbol, label) in self.cells.items():
            if key in targets or key in (self.selected, self.product):
                color = "red" if key == self.selected else "orangered" if key == self.product else "gold" if targets[key] == "product" else "orange"
                c.itemconfig(edge, state="disabled", outline=color)
            else:
                c.itemconfig(edge, state="hidden")
            if isinstance(key, tuple):
                f, r = key
                p = self.pieces[f][r]
                if p is None:
                    c.itemconfig(symbol, text="")
                else:
                    c.itemconfig(symbol, text=p.symbol, fill=(ACTED_COLORS if p.acted else COLORS)[p.player])
                n, color = (self.tile_minerals[f][r], "blue") if self.tile_minerals[f][r] else (self.supplies[f][r], "brown")
                c.itemconfig(label, text=f"{n}◆" if n else "", fill=color)

        if self.winner is None:
            bg, fg, text = COLORS[self.turn_player], COLORS[1 - self.turn_player], "Turn"
        elif self.winner == NEUTRAL:
            bg, fg, text = GRAY, COLORS[WHITE], "Draw"
        else:
            bg, fg, text = COLORS[self.winner], COLORS[1 - self.winner], "Win"
        c.itemconfig(self.turn_bg, fill=bg)
        c.itemconfig(self.turn_text, text=text, fill=fg)
        left = DRAW_TURNS + 1 - (self.turn - self.last_progress)
        c.itemconfig(self.ap_text, text="" if self.winner is not None else f"AP {self.ap - self.action_count}")
        c.itemconfig(self.draw_text, text="" if self.winner is not None or left > DRAW_TURNS else f"Draw in {left}",
                     fill="red" if left <= 2 else DARK)
        for player, (now, later) in enumerate(self.mineral_texts):
            c.itemconfig(now, text=self.minerals[player], fill=COLORS[player])
            c.itemconfig(later, text=self.next_minerals[player])

    def on_click(self, key):
        if self.turn_player not in self.control_players:
            return
        target = self.targets().get(key)
        if isinstance(target, int):
            self.command(ACT, *self.selected, target)
        elif target == "product":
            self.product = key
        elif key == self.product:
            self.product = None
        elif key == self.selected:
            self.selected = None
        elif isinstance(key, tuple) and list(self.action_ids(*key)):
            self.selected, self.product = key, None
        self.refresh()

    def on_turn(self):
        if self.turn_player in self.control_players and self.winner is None and self.action_count > 0:
            self.command(END_TURN)

    def on_undo(self):
        if self.actor in self.control_players and len(self.history) > 1:
            self.command(UNDO)

    def on_redo(self):
        if self.actor in self.control_players and self.futures:
            self.command(REDO)

    def command(self, kind, f=0, r=0, action_id=0):
        self.commit(kind, self.advance(kind, f, r, action_id))

    def advance(self, kind, f, r, action_id):
        """Change the board only and return the log text; history[-1] still holds the state before."""
        if kind == ACT:
            self.check(f, r, action_id)
            text = self.notation(f, r, action_id)
            self.act(f, r, action_id)
        elif kind == END_TURN:
            text = f"{PLAYER_NAMES[self.turn_player]}{self.turn:03}{PLAYER_NAMES[1 - self.turn_player]}{self.turn + 1:03}"
            self.end_turn()
            if self.winner is not None:
                text += "\n" + PLAYER_NAMES[self.winner] * 8
        elif kind == UNDO and len(self.history) > 1:
            text = "^^^^^^^^"
            self.load(self.history[-2])
        elif kind == REDO and self.futures:
            text = "vvvvvvvv"
            self.load(self.futures[-1])
        else:
            raise ValueError(f"Invalid command {kind}")
        return text

    def commit(self, kind, text):
        print(text)
        if kind == UNDO:
            self.futures.append(self.history.pop())
        elif kind == REDO:
            self.history.append(self.futures.pop())
        else:
            self.history.append(self.fork())
            self.futures.clear()
        self.selected = self.product = None
        self.refresh()


class AutoBoard(UIBoard):
    """policy(board) -> action or None plays for the players not in control_players."""

    def __init__(self, canvas, cfg, policy, control_players=(WHITE,)):
        self.policy, self.timer = policy, None
        super().__init__(canvas, cfg, control_players)

    @property
    def actor(self):
        return self.control_players[0] if self.winner is not None and self.control_players else self.turn_player

    def schedule(self, *call):
        """Replace the pending AI command, if any, by call (none: only cancel it)."""
        if self.timer is not None:
            self.canvas.after_cancel(self.timer)
        self.timer = self.canvas.after(AUTO_DELAY, *call) if call else None

    def command(self, kind, f=0, r=0, action_id=0):
        super().command(kind, f, r, action_id)
        if self.winner is None and self.turn_player not in self.control_players:
            if kind == UNDO and len(self.history) > 1 or kind == REDO and self.futures:
                self.schedule(self.command, kind)  # step through the AI's turn
            else:
                self.schedule(self.autoplay)

    def autoplay(self):
        a = self.policy(self)
        self.command(END_TURN) if a is None else self.command(ACT, *a)
