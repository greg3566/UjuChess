from copy import copy

WHITE, BLACK, NEUTRAL = 0, 1, 2
SIZE = 7
FILES, RANKS = "abcdefg", "7654321"
PLAYER_NAMES = "wbx"
DRAW_TURNS = 16

ORTHO = {(0, 1), (0, -1), (1, 0), (-1, 0)}
DIAG = {(1, 1), (1, -1), (-1, 1), (-1, -1)}


def ray(dirs):
    return {(df * i, fw * i) for df, fw in dirs for i in range(1, SIZE)}


class Piece:
    symbol = letter = ""
    cost = value = ap = code = 0
    moves = attacks = set()
    slide = harvests = False
    products = ()
    promotion = capture_promotion = None
    candidate_ids = ()  # ids of the actions this piece type can ever take

    def __init__(self, player, acted=False):
        self.player = player
        self.acted = acted


class Pawn(Piece):
    symbol, letter, cost, value = "♟", "P", 2, 2
    moves = {(0, 1), (1, 0), (-1, 0)}
    attacks = {(1, 1), (-1, 1)}
    harvests = True


class Sergeant(Piece):
    symbol, letter, value = "V", "S", 2
    moves = attacks = ORTHO | {(1, 1), (-1, 1)}


class Bishop(Piece):
    symbol, letter, cost, value = "♝", "B", 3, 3
    moves = attacks = ray(DIAG)
    slide = True


class Knight(Piece):
    symbol, letter, cost, value = "♞", "N", 3, 3
    moves = attacks = {(a * x, b * y) for a, b in [(1, 2), (2, 1)] for x in (1, -1) for y in (1, -1)}


class Rook(Piece):
    symbol, letter, cost, value = "♜", "R", 5, 5
    moves = attacks = ray(ORTHO)
    slide = True


class Queen(Piece):
    symbol, letter, cost, value = "♛", "Q", 9, 9
    moves = attacks = ray(ORTHO | DIAG)
    slide = True


class General(Piece):
    symbol, letter, cost, value, ap = "☆", "G", 4, 6, 1
    moves = ORTHO
    attacks = {(1, 0), (-1, 0)}


class King(General):
    symbol, letter, cost, value, ap = "♚", "K", 0, 12, 2


class Asteroid(Piece):
    symbol, letter = "⛰️", "A"


Pawn.promotion = Sergeant.promotion = General
Pawn.capture_promotion = Sergeant
King.products = (Pawn, Bishop, Knight, Rook)
General.products = King.products + (Queen,)


class Action:
    progress = True
    df = fw = 0

    def target(self, f, r, piece):
        tf, tr = f + self.df, r + (-self.fw if piece.player == WHITE else self.fw)
        return (tf, tr) if 0 <= tf < SIZE and 0 <= tr < SIZE else None


class Move(Action):
    progress = False  # only attacks progress

    def __init__(self, df, fw):
        self.df, self.fw = df, fw

    def allowed(self, cls):
        return (self.df, self.fw) in cls.moves | cls.attacks

    def valid(self, board, f, r, piece):
        t = self.target(f, r, piece)
        if t is None:
            return False
        target = board.pieces[t[0]][t[1]]
        if target is None:
            ok = (self.df, self.fw) in piece.moves
        elif target.player == piece.player:
            return False
        else:
            ok = (self.df, self.fw) in piece.attacks and (target.player == NEUTRAL or board.action_count == 0)
        return ok and (not piece.slide or board.clear_path(f, r, *t))

    def apply(self, board, f, r, piece):
        tf, tr = self.target(f, r, piece)
        target = board.pieces[tf][tr]
        if target is not None:
            board.last_progress = board.turn
            if target.player != NEUTRAL:
                board.action_count = board.ap
                if piece.capture_promotion:
                    piece = piece.capture_promotion(piece.player, acted=True)
        board.pieces[f][r] = None
        board.place(tf, tr, piece)

    def sign(self, board, f, r, piece):
        tf, tr = self.target(f, r, piece)
        target = board.pieces[tf][tr]
        return "--" if target is None else "x" + target.letter


class Produce(Action):
    def __init__(self, product, df, fw):
        self.product, self.df, self.fw = product, df, fw

    def allowed(self, cls):
        return self.product in cls.products

    def valid(self, board, f, r, piece):
        t = self.target(f, r, piece)
        return t is not None and board.pieces[t[0]][t[1]] is None and board.minerals[piece.player] >= self.product.cost

    def apply(self, board, f, r, piece):
        board.minerals[piece.player] -= self.product.cost
        board.place(*self.target(f, r, piece), self.product(piece.player, acted=True))

    def sign(self, board, f, r, piece):
        return "*" + self.product.letter


class Promote(Action):
    promotion = General

    def allowed(self, cls):
        return cls.promotion is self.promotion

    def valid(self, board, f, r, piece):
        return board.minerals[piece.player] >= self.promotion.cost

    def apply(self, board, f, r, piece):
        board.minerals[piece.player] -= self.promotion.cost
        board.pieces[f][r] = self.promotion(piece.player, acted=True)

    def sign(self, board, f, r, piece):
        return "=" + self.promotion.letter


class Harvest(Action):
    def allowed(self, cls):
        return cls.harvests

    def valid(self, board, f, r, piece):
        return board.tile_minerals[f][r] > 0

    def apply(self, board, f, r, piece):
        board.next_minerals[piece.player] += board.tile_minerals[f][r]

    def sign(self, board, f, r, piece):
        return f"${board.tile_minerals[f][r]}"


# Action ids are shared by the network protocol: keep the order.
ACTIONS = (
    [Move(*d) for i in range(1, SIZE) for d in [(i, 0), (-i, 0), (0, i), (0, -i)]]
    + [Move(*d) for i in range(1, SIZE) for d in [(i, i), (-i, i), (i, -i), (-i, -i)]]
    + [Move(*d) for d in [(2, 1), (-2, 1), (2, -1), (-2, -1), (1, 2), (-1, 2), (1, -2), (-1, -2)]]
    + [Produce(p, *d) for p in [Pawn, Knight, Bishop, Rook, Queen] for d in [(1, 0), (-1, 0), (0, -1)]]
    + [Promote(), Harvest()]
)
PIECES = {cls.__name__: cls for cls in [Pawn, Sergeant, Bishop, Knight, Rook, Queen, General, King, Asteroid]}
for code, cls in enumerate(PIECES.values()):
    cls.code = code
    cls.candidate_ids = [i for i, a in enumerate(ACTIONS) if a.allowed(cls)]

STATE = ["turn", "action_count", "ap", "minerals", "next_minerals", "last_progress", "winner", "pieces", "supplies",
         "positions"]


def square(name):
    return FILES.index(name[0]), RANKS.index(name[1])


def grid(cells, empty=0):
    g = [[empty] * SIZE for _ in range(SIZE)]
    for name, v in cells.items():
        f, r = square(name)
        g[f][r] = v
    return g


class Board:
    def __init__(self, cfg):
        m = cfg["map"]
        self.tile_minerals = grid(m["minerals"])
        self.supplies = grid(m["supplies"])
        self.pieces = grid({k: PIECES[v[:-1]](int(v[-1])) for k, v in m["setups"].items()}, None)
        self.minerals = list(cfg["init_minerals"])
        self.next_minerals = [0, 0]
        self.turn = 0
        self.last_progress = -1
        self.winner = None
        self.positions = []  # at the start of each turn
        self.start_turn()

    @property
    def turn_player(self):
        return self.turn % 2

    def start_turn(self):
        own = [p for col in self.pieces for p in col if p is not None and p.player == self.turn_player]
        for p in own:
            p.acted = False
        self.ap = sum(p.ap for p in own) - (self.turn == 0)
        self.action_count = 0
        for player in (WHITE, BLACK):
            self.minerals[player] += self.next_minerals[player]
            self.next_minerals[player] = 0
        pieces = supplies = 0
        for f in range(SIZE):
            for r in range(SIZE):
                p = self.pieces[f][r]
                pieces = pieces * 28 + (0 if p is None else 3 * p.code + p.player + 1)
                supplies = supplies * 2 + (self.supplies[f][r] > 0)
        position = (pieces, self.turn_player, *self.minerals, supplies)
        self.positions.append(position)
        if not any(self.legal()):
            self.winner = 1 - self.turn_player
        elif self.turn - self.last_progress > DRAW_TURNS or self.positions.count(position) >= 3:
            self.winner = NEUTRAL

    def action_ids(self, f, r):
        p = self.pieces[f][r]
        if self.winner is not None or p is None or p.player != self.turn_player or p.acted or self.action_count >= self.ap:
            return
        for i in p.candidate_ids:
            if ACTIONS[i].valid(self, f, r, p):
                yield i

    def check(self, f, r, action_id):
        if not (0 <= f < SIZE and 0 <= r < SIZE and action_id in self.action_ids(f, r)):
            raise ValueError(f"Illegal action {action_id} at ({f}, {r})")

    def legal(self):
        for f in range(SIZE):
            for r in range(SIZE):
                for i in self.action_ids(f, r):
                    yield f, r, i

    def act(self, f, r, action_id):
        self.check(f, r, action_id)
        p, a = self.pieces[f][r], ACTIONS[action_id]
        p.acted = True
        self.action_count += 1
        if a.progress:
            self.last_progress = self.turn
        a.apply(self, f, r, p)

    def end_turn(self):
        if self.winner is not None or self.action_count == 0:
            raise ValueError("Cannot end the turn")
        self.turn += 1
        self.start_turn()

    def place(self, f, r, piece):
        self.pieces[f][r] = piece
        self.next_minerals[piece.player] += self.supplies[f][r]
        self.supplies[f][r] = 0

    def clear_path(self, f, r, tf, tr):
        n = max(abs(tf - f), abs(tr - r))
        sf, sr = (tf - f) // n, (tr - r) // n
        return all(self.pieces[f + i * sf][r + i * sr] is None for i in range(1, n))

    def load(self, board):
        """Take the state of a fork, which stays intact."""
        b = board.fork()
        for k in STATE:
            setattr(self, k, getattr(b, k))

    def fork(self):
        """A copy to try actions on or to load later."""
        b = copy(self)
        b.minerals, b.next_minerals = self.minerals[:], self.next_minerals[:]
        b.pieces = [[None if p is None else type(p)(p.player, p.acted) for p in col] for col in self.pieces]
        b.supplies = [col[:] for col in self.supplies]
        b.positions = self.positions[:]
        return b

    def notation(self, f, r, action_id):
        p, a = self.pieces[f][r], ACTIONS[action_id]
        tf, tr = a.target(f, r, p)
        return f"{PLAYER_NAMES[p.player]}{p.letter}{FILES[f]}{RANKS[r]}{a.sign(self, f, r, p)}{FILES[tf]}{RANKS[tr]}"
