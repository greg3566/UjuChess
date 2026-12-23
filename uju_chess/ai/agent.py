import torch
from uju_chess.ai.encode import encode, index, options
from uju_chess.ai.model import Net
from uju_chess.rules import NEUTRAL


def result(board, player):
    return 0.0 if board.winner == NEUTRAL else 1.0 if board.winner == player else -1.0


def sigma(board, player):
    return 0 if board.winner is not None else 1 if board.turn_player == player else -1


def after(board, a):
    """A copy of the board after step a: the action, then the end of the turn if nothing else is possible."""
    b = board.fork()
    if a is not None:
        b.act(*a)
    if a is None or not any(b.legal()):
        b.end_turn()
    return b


class Agent:
    """Policy of a checkpoint: pi' = softmax(lam * logits + beta * Q) over the options, Q = r or gamma * sigma * V
    after the option; sampled in the first explore turns, its argmax after."""

    def __init__(self, path, beta=8, lam=0.9, gamma=0.998, explore=20):
        self.net, self.beta, self.lam, self.gamma, self.explore = Net.load(path), beta, lam, gamma, explore

    @torch.no_grad()
    def logits(self, board, opts):
        me = board.turn_player
        kids = [after(board, a) for a in opts]
        x = lambda boards: [torch.tensor(t) for t in zip(*map(encode, boards))]
        policy = self.net(*x([board]))[0][0]
        live = [c for c in kids if c.winner is None]
        v = iter(torch.tanh(self.net(*x(live), True) / 2).tolist() if live else [])
        q = torch.tensor([result(c, me) if c.winner is not None else self.gamma * sigma(c, me) * next(v) for c in kids])
        return self.lam * policy[[index(board, a) for a in opts]] + self.beta * q

    def __call__(self, board):
        opts = options(board)
        logits = self.logits(board, opts)
        return opts[torch.multinomial(torch.softmax(logits, 0), 1).item() if board.turn < self.explore
                    else logits.argmax().item()]
