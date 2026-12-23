import math
import random
from copy import copy
from dataclasses import dataclass
from uju_chess.rules import ACTIONS, NEUTRAL, SIZE

WIN = 100


def pieces(board, player):
    for f in range(SIZE):
        for r in range(SIZE):
            p = board.pieces[f][r]
            if p is not None and p.player == player:
                yield f, r, p


def victims(board, player):
    """Opponent pieces player could take on a fresh turn."""
    b = copy(board)
    b.action_count = 0
    found = []
    for f, r, p in pieces(board, player):
        for i in p.candidate_ids:
            if ACTIONS[i].valid(b, f, r, p):
                tf, tr = ACTIONS[i].target(f, r, p)
                q = b.pieces[tf][tr]
                if q is not None and q.player == 1 - player and q not in found:
                    found.append(q)
    return sorted(found, key=lambda q: -q.value)


@dataclass
class Heuristic:
    """Policy: heuristic(board) -> a random legal action or None, with probability ~ exp(beta * weight)."""
    beta: float = 6
    mineral: float = 0.9  # value of a mineral
    tile: float = 0.5  # pawn on a mineral tile: tile * minerals - tile_bias
    tile_bias: float = 0.5
    threat0: float = 1  # best capture left after dodging
    threat1: float = 0.2  # best of the others

    def threat(self, board, player):
        opp, targets = 1 - player, victims(board, player)
        if board.turn_player == opp:
            dodgers = [q for q in targets if not q.acted][:board.ap - board.action_count]
        else:
            dodgers = targets[:sum(q.ap for _, _, q in pieces(board, opp)) if board.action_count else 0]
        hit = next((q for q in targets if q not in dodgers), None)
        rest = [q for q in targets if q is not hit]
        return self.threat0 * (hit.value if hit else 0) + self.threat1 * (rest[0].value if rest else 0)

    def side(self, board, player):
        own = list(pieces(board, player))
        tiles = sorted((board.tile_minerals[f][r] for f, r, p in own if p.harvests and board.tile_minerals[f][r]), reverse=True)
        ready = sorted((board.tile_minerals[f][r] for f, r, p in own
                        if p.harvests and not p.acted and board.tile_minerals[f][r]), reverse=True)
        left = board.ap - board.action_count if board.turn_player == player else 0
        return (sum(p.value for _, _, p in own)
                + self.mineral * min(board.minerals[player] + board.next_minerals[player], 15)
                + self.mineral * sum(ready[:left])  # harvestable this turn
                + sum(self.tile * m - self.tile_bias for m in tiles[:sum(p.ap for _, _, p in own)])
                + self.threat(board, player))

    def score(self, board, player):
        """Value of the board for player, in piece values."""
        if board.winner is not None:
            return 0 if board.winner == NEUTRAL else WIN if board.winner == player else -WIN
        return self.side(board, player) - self.side(board, 1 - player)

    def weight(self, board, action):
        """Board score after the step: an action of Board.legal(), or None (end the turn); if it ends the turn, the
        result if the game ends, else with no AP left."""
        after = board.fork()
        if action is not None:
            after.act(*action)
        if action is None or not any(after.legal()):
            end = after.fork()
            end.end_turn()
            if end.winner is not None:
                return self.score(end, board.turn_player)
            after.action_count = after.ap
        return self.score(after, board.turn_player)

    def logits(self, board, options):
        return [self.beta * self.weight(board, a) for a in options]

    def __call__(self, board):
        options = list(board.legal()) + [None] * (board.action_count > 0)
        logits = self.logits(board, options)
        top = max(logits)
        return random.choices(options, [math.exp(l - top) for l in logits])[0]
