from uju_chess.config import load
from uju_chess.ui import UIBoard, window

if __name__ == "__main__":
    root, canvas = window("Uju Chess")
    UIBoard(canvas, load())
    root.mainloop()
