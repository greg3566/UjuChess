from uju_chess.config import load
from uju_chess.net import SocketBoard
from uju_chess.ui import window

if __name__ == "__main__":
    root, canvas = window("Uju Chess client")
    cfg = load()
    SocketBoard(canvas, cfg, cfg["serverip"])
    root.mainloop()
