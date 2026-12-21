"""Physical barrier: an Arduino Uno on a USB cable lifts an SG90 servo when the gate opens.

The server sends one line per opening over the USB serial port:

    OPEN ENTER\\n   -> entrance servo goes up, waits, comes down
    OPEN EXIT\\n    -> exit servo does the same

The Arduino answers "OK ENTER" / "OK EXIT" (sketch: arduino/barrier/barrier.ino).

Port: set the BARRIER_PORT environment variable (e.g. COM3 on Windows,
/dev/ttyACM0 on Linux; "off" turns the Arduino off). Without it the first port that looks like an Arduino
is used. If pyserial is missing or no board is plugged in, the app works as
before and only the on-screen barrier moves.
"""
import os
import threading
import time

BAUD = 9600
try:
    import serial
    from serial.tools import list_ports
except ImportError:          # pyserial not installed: barrier stays virtual
    serial = None
    list_ports = None


def find_port():
    """BARRIER_PORT if set, otherwise the first USB port that looks like an Arduino."""
    if os.environ.get("BARRIER_PORT"):
        return None if os.environ["BARRIER_PORT"].lower() == "off" else os.environ["BARRIER_PORT"]
    if not list_ports:
        return None
    for p in list_ports.comports():
        text = f"{p.description} {p.manufacturer or ''}".lower()
        if p.vid in (0x2341, 0x2A03, 0x1A86) or "arduino" in text or "ch340" in text:
            return p.device
    return None


class Barrier:
    def __init__(self):
        self.port = None
        self.dev = None
        self.error = None
        self.last = None
        self._lock = threading.Lock()

    def connect(self):
        """Open the serial port. Opening it restarts the Uno, so wait for its READY line."""
        if serial is None:
            self.error = "no_pyserial"
            return False
        port = find_port()
        if not port:
            self.error = "no_board"
            return False
        try:
            self.dev = serial.Serial(port, BAUD, timeout=1)
            self.port = port
            deadline = time.time() + 4
            while time.time() < deadline:
                if self.dev.readline().decode(errors="ignore").strip() == "READY":
                    break
            self.error = None
            print(f"Arduino barrier on {port}")
            return True
        except Exception as e:      # port busy (Arduino IDE serial monitor open?) or unplugged
            self.dev, self.error = None, str(e)[:120]
            return False

    def start(self):
        """Connect in the background at server start, so the first car does not wait for the Uno to boot."""
        def go():
            with self._lock:
                if self.dev is None:
                    self.connect()
        threading.Thread(target=go, daemon=True).start()

    @property
    def ready(self):
        return self.dev is not None

    def open(self, kind="enter"):
        """Lift the entrance or exit arm. Never raises: a broken cable must not break the gate logic."""
        cmd = "EXIT" if kind == "exit" else "ENTER"
        with self._lock:
            if self.dev is None and not self.connect():
                return False
            try:
                self.dev.write(f"OPEN {cmd}\n".encode())
                self.dev.flush()
                self.last = {"cmd": cmd, "ts": time.time()}
                return True
            except Exception as e:  # cable pulled out: try to reconnect next time
                self.error = str(e)[:120]
                try:
                    self.dev.close()
                except Exception:
                    pass
                self.dev = None
                return False

    def status(self):
        return {"ready": self.ready, "port": self.port, "error": self.error, "last": self.last}
