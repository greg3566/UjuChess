from uju_chess.config import load
from uju_chess.net import SocketBoard
from uju_chess.ui import window

if __name__ == "__main__":
    root, canvas = window("Uju Chess server")
    SocketBoard(canvas, load())
    root.mainloop()
