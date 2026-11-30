import json
import random
import socket
import struct
import sys
import threading
import time
import traceback
import zlib
from uju_chess.rules import BLACK, WHITE
from uju_chess.ui import ACT, COLORS, END_TURN, REDO, UNDO, UIBoard

VERSION = b"p.261130dev"
PORT = 50010
PING_INTERVAL, TIMEOUT = 1, 5
HELLO, PING = 4, 5
FORMATS = {
    HELLO: "!B11sLLbL",  # version, config hash, session, sender's player, commands applied
    PING: "!B",
    **dict.fromkeys([ACT, END_TURN, UNDO, REDO], "!B3BL"),  # file, rank, action id, state hash after applying
}


def digest(board):
    pieces = [(p.letter, p.player, p.acted) if p else None for col in board.pieces for p in col]
    state = (board.turn, board.action_count, board.ap, board.minerals, board.next_minerals,
             board.last_progress, board.winner, board.supplies, pieces)
    return zlib.crc32(repr(state).encode())


class SocketBoard(UIBoard):
    def __init__(self, canvas, cfg, host=None):
        """host=None: server, else client connecting to host."""
        super().__init__(canvas, cfg, control_players=())
        self.host = host
        self.name = canvas.winfo_toplevel().title()
        self.config_hash = zlib.crc32(json.dumps({**cfg, "serverip": ""}, sort_keys=True).encode())
        self.player = random.choice([WHITE, BLACK]) if host is None else None
        self.session = random.randrange(1, 2**32) if host is None else 0
        self.log = []  # every command frame, in order
        self.sock = self.listener = self.dialer = self.dialed = None
        self.stopped = False
        self.disconnect("Waiting" if host is None else "Connecting")
        if host is None:
            try:
                self.listener = socket.create_server(("", PORT))
                self.listener.setblocking(False)
            except OSError:
                self.stop(f"Port {PORT} in use")
                return
        self.poll()

    def command(self, kind, f=0, r=0, action_id=0):
        super().command(kind, f, r, action_id)
        frame = struct.pack(FORMATS[kind], kind, f, r, action_id, digest(self))
        self.log.append(frame)
        self.send(frame)

    def send(self, data):
        self.out += data
        self.last_send = time.monotonic()

    def set_status(self, status):
        print(status, file=sys.stderr)
        color = "" if self.player is None else f" ({COLORS[self.player]})"
        self.canvas.winfo_toplevel().title(f"{self.name}{color} - {status}")

    def disconnect(self, status=None):
        if self.sock is not None:
            self.sock.close()
        self.sock, self.peer_count, self.control_players = None, None, ()
        if status:
            self.set_status(status)
        self.refresh()

    def stop(self, status):
        self.disconnect(status)
        if self.listener is not None:
            self.listener.close()
        self.stopped = True

    def dial(self):  # worker thread, so that connecting never blocks the UI
        try:
            self.dialed = socket.create_connection((self.host, PORT), timeout=TIMEOUT)
        except OSError:
            time.sleep(1)

    def connect(self):
        if self.host is None:
            try:
                sock, _ = self.listener.accept()
            except OSError:
                return
            if self.sock is not None:  # one peer at a time
                sock.close()
                return
        elif self.sock is None and not (self.dialer and self.dialer.is_alive()):
            sock, self.dialed = self.dialed, None
            if sock is None:
                self.dialer = threading.Thread(target=self.dial, daemon=True)
                self.dialer.start()
                return
        else:
            return
        sock.setblocking(False)
        self.sock, self.buffer, self.out = sock, b"", b""
        self.last_recv = time.monotonic()
        player = -1 if self.player is None else self.player
        self.send(struct.pack(FORMATS[HELLO], HELLO, VERSION, self.config_hash, self.session, player, len(self.log)))

    def poll(self):
        try:
            self.connect()
            if self.sock is not None and self.out:  # send first so a rejected peer still gets our HELLO
                try:
                    self.out = self.out[self.sock.send(self.out):]
                except BlockingIOError:
                    pass
            if self.sock is not None:
                self.receive()
            if self.sock is not None:
                now = time.monotonic()
                if now - self.last_recv > TIMEOUT:
                    raise ConnectionError("Timed out")
                if now - self.last_send > PING_INTERVAL:
                    self.send(struct.pack(FORMATS[PING], PING))
                if not self.control_players and self.peer_count is not None and len(self.log) >= self.peer_count:
                    self.control_players = (self.player,)
                    self.set_status("Connected")
                    self.refresh()
        except OSError as e:
            print(f"Connection lost: {e!r}", file=sys.stderr)
            self.disconnect("Disconnected" if self.control_players else None)  # else keep the reason shown
        except Exception:
            traceback.print_exc()
            self.stop("Error")
        if not self.stopped:
            self.canvas.after(50, self.poll)

    def receive(self):
        error = None
        try:
            while chunk := self.sock.recv(4096):
                self.buffer += chunk
                self.last_recv = time.monotonic()
            error = ConnectionError("Closed by peer")
        except BlockingIOError:
            pass
        except OSError as e:
            error = e
        while self.buffer and self.sock is not None:
            if self.buffer[0] not in FORMATS:
                raise ConnectionError("Unknown frame")
            fmt = FORMATS[self.buffer[0]]
            size = struct.calcsize(fmt)
            if len(self.buffer) < size:
                break
            frame, self.buffer = self.buffer[:size], self.buffer[size:]
            kind, *data = struct.unpack(fmt, frame)
            if (kind == HELLO) != (self.peer_count is None):
                raise ConnectionError("Unexpected frame")
            if kind == HELLO:
                self.hello(*data)
            elif kind != PING:
                self.apply(kind, frame, *data)
        if error and self.sock is not None:  # only after the frames received before it
            raise error

    def hello(self, version, config_hash, session, player, count):
        reject = self.set_status if self.host is None else self.stop  # the server waits for the client to close
        version = version.rstrip(b"\0")
        if version != VERSION:
            return reject(f"Version mismatch ({version.decode(errors='replace')})")
        if config_hash != self.config_hash:
            return reject("Config mismatch")
        if not self.session:
            self.session, self.player = session, 1 - player
        elif session not in (0, self.session):
            return reject("Session mismatch")
        self.peer_count = count
        self.send(b"".join(self.log[count:]))

    def apply(self, kind, frame, f, r, action_id, state_hash):
        try:
            # Commands come from the sender as actor; a client catching up also replays its own from the server's log.
            if self.actor == self.player and (self.host is None or len(self.log) >= self.peer_count):
                raise ValueError("out of turn")
            text = self.advance(kind, f, r, action_id)
            if digest(self) != state_hash:
                raise ValueError("state hash mismatch")
        except ValueError as e:
            print(f"Rejected command {len(self.log) + 1}: {e}", file=sys.stderr)
            if self.host is not None:
                return self.stop("Desync")
            self.load(self.history[-1])  # the server only drops the connection
            raise ConnectionError("Rejected command")
        self.commit(kind, text)
        self.log.append(frame)
