from uju_chess.ai import Heuristic
from uju_chess.config import load
from uju_chess.ui import AutoBoard, window

if __name__ == "__main__":
    root, canvas = window("Uju Chess auto")
    AutoBoard(canvas, load(), Heuristic())
    root.mainloop()
