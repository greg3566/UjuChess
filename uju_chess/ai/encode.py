"""Board -> network input and action -> network output index, from the turn player's view (standard library only).

Black's view is the board rotated by 180 degrees. Forward is already relative to the player, so only the file
direction of an action flips: (df, fw) becomes (-df, fw).
Input: planes[c * AREA + f * SIZE + r] for CHANNELS channels, and SCALARS scalars.
Output: index action_id * AREA + f * SIZE + r for a piece action, END for ending the turn.
"""
from math import tanh

from uju_chess.rules import ACTIONS, BLACK, DRAW_TURNS, NEUTRAL, PIECES, SIZE

AREA = SIZE * SIZE
KINDS = [cls for name, cls in PIECES.items() if name != "Asteroid"]
KIND = {cls: i for i, cls in enumerate(KINDS)}
OWN, OPP = 0, len(KINDS)
ASTEROID, READY, MINERAL = 2 * len(KINDS), 2 * len(KINDS) + 1, 2 * len(KINDS) + 2
CHANNELS = 2 * len(KINDS) + 3
SCALARS = 7
END = len(ACTIONS) * AREA
OUTPUTS = END + 1
MINERAL_SCALE, AP_SCALE = 16, 5


def _mirror(a):
    return next(j for j, b in enumerate(ACTIONS) if type(b) is type(a) and (b.df, b.fw) == (-a.df, a.fw)
                and getattr(b, "product", None) is getattr(a, "product", None))


MIRROR = [_mirror(a) for a in ACTIONS]
assert all(MIRROR[MIRROR[i]] == i for i in range(len(ACTIONS)))


def index(board, action):
    """Output index of an action of Board.legal(), or None (end the turn)."""
    if action is None:
        return END
    f, r, i = action
    if board.turn_player == BLACK:
        return MIRROR[i] * AREA + AREA - 1 - f * SIZE - r
    return i * AREA + f * SIZE + r


def options(board):
    """The legal actions, and None if the turn can be ended."""
    return list(board.legal()) + [None] * (board.winner is None and board.action_count > 0)


def encode(board):
    """(planes, scalars) as flat lists of floats."""
    me, opp = board.turn_player, 1 - board.turn_player
    planes, opp_ap = [0.0] * (CHANNELS * AREA), 0
    for f, col in enumerate(board.pieces):
        for r, p in enumerate(col):
            sq = AREA - 1 - f * SIZE - r if me == BLACK else f * SIZE + r
            planes[MINERAL * AREA + sq] = board.tile_minerals[f][r] / 3
            if p is None:
                continue
            if p.player == me:
                planes[(OWN + KIND[type(p)]) * AREA + sq] = 1.0
                planes[READY * AREA + sq] = float(not p.acted)
            elif p.player == NEUTRAL:
                planes[ASTEROID * AREA + sq] = 1.0
            else:
                planes[(OPP + KIND[type(p)]) * AREA + sq] = 1.0
                opp_ap += p.ap
    scalars = [tanh(2 * x) for x in (
        board.minerals[me] / MINERAL_SCALE,
        board.next_minerals[me] / MINERAL_SCALE,
        board.minerals[opp] / MINERAL_SCALE,
        (board.ap - board.action_count) / AP_SCALE,
        opp_ap / AP_SCALE,
        float(board.action_count == 0),  # opponent pieces can be taken only by the first action
        (DRAW_TURNS - (board.turn - board.last_progress)) / DRAW_TURNS,
    )]
    return planes, scalars
