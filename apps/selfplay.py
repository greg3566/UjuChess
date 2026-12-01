import argparse
from collections import Counter
from uju_chess.ai.heuristic import Heuristic
from uju_chess.config import load
from uju_chess.rules import BLACK, NEUTRAL, PLAYER_NAMES, WHITE, Board

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Heuristic self-play without UI")
    parser.add_argument("-n", "--games", type=int, default=100)
    parser.add_argument("-b", "--beta", type=float, nargs=2, default=[6, 6], metavar=("WHITE", "BLACK"))
    args = parser.parse_args()
    cfg, results, agents = load(), Counter(), [Heuristic(b) for b in args.beta]
    for game in range(args.games):
        board = Board(cfg)
        while board.winner is None:
            a = agents[board.turn_player](board)
            board.end_turn() if a is None else board.act(*a)
        results[board.winner] += 1
        print(f"Game {game + 1}: {PLAYER_NAMES[board.winner]}, {board.turn} turns")
    print(" ".join(f"{PLAYER_NAMES[p]} {results[p]}" for p in (WHITE, BLACK, NEUTRAL)))
