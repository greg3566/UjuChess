import argparse
import itertools
import math
import time
from multiprocessing import Pool
from uju_chess.ai.heuristic import Heuristic
from uju_chess.config import load
from uju_chess.rules import NEUTRAL, Board


def init(agents):
    global AGENTS, CFG
    AGENTS, CFG = agents, load()


def play(job):
    i, j, g = job  # agent i is white on even g
    players = (i, j) if g % 2 == 0 else (j, i)
    board = Board(CFG)
    while board.winner is None:
        a = AGENTS[players[board.turn_player]](board)
        board.end_turn() if a is None else board.act(*a)
    s = 0.5 if board.winner == NEUTRAL else float(players[board.winner] == i)
    return i, j, s, board.turn, board.winner


def inverse(m):  # Gauss-Jordan
    n = len(m)
    a = [row[:] + [float(i == j) for j in range(n)] for i, row in enumerate(m)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(a[r][c]))
        a[c], a[p] = a[p], a[c]
        a[c] = [x / a[c][c] for x in a[c]]
        for r in range(n):
            if r != c:
                a[r] = [x - a[r][c] * y for x, y in zip(a[r], a[c])]
    return [row[n:] for row in a]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Round-robin Elo of Heuristic agents, e.g. base beta=5 tile=0.4,tile_bias=0.4")
    parser.add_argument("agents", nargs="+", help="comma-separated Heuristic fields; anything without '=' is the default")
    parser.add_argument("-n", "--games", type=int, default=1000, help="per pair, colors alternate")
    args = parser.parse_args()
    agents = [Heuristic(**{k: float(v) for k, v in (kv.split("=") for kv in spec.split(",") if "=" in kv)})
              for spec in args.agents]
    n, t0 = len(agents), time.time()
    jobs = [(i, j, g) for i, j in itertools.combinations(range(n), 2) for g in range(args.games)]
    S, N = [[0.0] * n for _ in range(n)], [[0] * n for _ in range(n)]
    draws = turns = white_wins = 0
    with Pool(initializer=init, initargs=(agents,)) as pool:
        for i, j, s, t, w in pool.imap_unordered(play, jobs, chunksize=50):
            S[i][j] += s; S[j][i] += 1 - s; N[i][j] += 1; N[j][i] += 1
            draws += w == NEUTRAL; turns += t; white_wins += w == 0
    # Bradley-Terry MLE on the logistic scale (draw = half win), Newton steps, agent 0 fixed at 0,
    # with games * 0.0005 virtual wins and losses per pair so that sweeps stay finite
    prior = args.games * 0.0005
    Sf = [[s + prior * (i != j) for j, s in enumerate(row)] for i, row in enumerate(S)]
    Nf = [[m + 2 * prior * (i != j) for j, m in enumerate(row)] for i, row in enumerate(N)]
    r = [0.0] * n
    for _ in range(100):
        p = [[1 / (1 + math.exp(r[j] - r[i])) for j in range(n)] for i in range(n)]
        grad = [sum(Sf[i][j] - Nf[i][j] * p[i][j] for j in range(n)) for i in range(n)]
        info = [[-Nf[i][j] * p[i][j] * (1 - p[i][j]) for j in range(n)] for i in range(n)]
        for i in range(n):
            info[i][i] = -sum(info[i][j] for j in range(n) if j != i)
        cov = inverse([row[1:] for row in info[1:]])
        step = [sum(c * g for c, g in zip(row, grad[1:])) for row in cov]
        r[1:] = [x + s for x, s in zip(r[1:], step)]
        if max(map(abs, step)) < 1e-10:
            break
    else:
        print("warning: Elo fit did not converge")
    se = [0.0] + [math.sqrt(cov[i][i]) for i in range(n - 1)]
    k, w = 400 / math.log(10), max(len(a) for a in args.agents)
    print(f"{len(jobs)} games, {time.time() - t0:.0f}s, avg {turns / len(jobs):.0f} turns, "
          f"draws {draws / len(jobs):.1%}, white wins {white_wins / len(jobs):.1%}")
    print(f"{'agent':<{w}}    Elo  95% CI  score vs field")
    for a, e, s, row_s, row_n in zip(args.agents, r, se, S, N):
        print(f"{a:<{w}} {e * k:+6.0f}    +-{1.96 * s * k:3.0f}  {sum(row_s) / sum(row_n):.1%}")
    print("pairwise score of row vs column:")
    for a, row_s, row_n in zip(args.agents, S, N):
        print(f"{a:<{w}} " + " ".join("   -" if m == 0 else f"{s / m:.2f}" for s, m in zip(row_s, row_n)))
