import argparse
import os
from uju_chess.ai.heuristic import Heuristic
from uju_chess.config import load
from uju_chess.ui import AutoBoard, window

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play against an AI: a checkpoint's Agent, or Heuristic() if it is missing")
    parser.add_argument("checkpoint", nargs="?", default="models/best.pt")
    parser.add_argument("--beta", type=float, default=10)
    parser.add_argument("--lam", type=float, default=0.9)
    parser.add_argument("--explore", type=int, default=20, help="turns sampled before playing the argmax")
    args = parser.parse_args()
    if os.path.exists(args.checkpoint):
        from uju_chess.ai.agent import Agent
        policy = Agent(args.checkpoint, args.beta, args.lam, explore=args.explore)
    else:
        policy = Heuristic()
    root, canvas = window("Uju Chess auto")
    AutoBoard(canvas, load(), policy)
    root.mainloop()
