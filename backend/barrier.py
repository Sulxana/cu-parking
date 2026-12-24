"""The printed model barrier: an Arduino UNO with a servo on the laptop's USB (arduino/CU_Barrier).

The server decides, the Arduino only moves. One background thread owns the USB port and speaks three words:
"?" -> "CU_GATE_V1" (is it our board?), "1" -> "ACK" (raise it). The board lowers the barrier by itself after
5 seconds. No answer means "failed": the guard sees it on the card and may raise the barrier again.

CU_GATE_PORT: "auto" (default) finds the board, "COM11" names it, "off" switches this part off.
Without a board the site works as before, on the screen only. Only a board that was there and got lost stops
the cars: otherwise the screen would say "open", and take the money, in front of a closed barrier.
"""
import queue
import threading
import time

BOARDS = {0x2341, 0x2A03, 0x1A86, 0x0403, 0x10C4}      # USB makers: Arduino (two), and the CH340, FTDI, CP210x chips of the copies
HELLO, OK = b"CU_GATE_V1", b"ACK"
TOO_LATE_S = 2.0                                       # an order that waited longer is dropped: the car may be gone


class Barrier:
    def __init__(self, port="off"):
        self.port = (port or "").strip() or "off"
        self.enabled = self.port.lower() != "off"
        self.device = None                             # the port of the connected board
        self.seen = False                              # was a board connected since the start?
        self.virtual = False                           # the guard chose to go on without it
        self.last = None                               # the last order: {"id", "state": sending | ack | failed}
        self.count = 0
        self.orders = queue.Queue(maxsize=8)
        self.ready, self.stop = threading.Event(), threading.Event()
        self.thread = None

    def start(self):
        if not self.enabled:
            return
        try:
            import serial
            from serial.tools import list_ports
        except ImportError:
            print("Barrier: pyserial is not installed, the barrier works on the screen only", flush=True)
            self.enabled = False
            return
        self.thread = threading.Thread(target=self._run, args=(serial.Serial, list_ports.comports), daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)

    def status(self):
        """For the guard's screen."""
        return {"on": self.seen and not self.virtual, "ready": self.ready.is_set(), "seen": self.seen,
                "virtual": self.virtual, "last": self.last}

    def lost(self):
        """A board was there and does not answer now: no car may be let through on the screen alone."""
        return self.seen and not self.virtual and not self.ready.is_set()

    def raise_it(self):
        """Order one lift. Returns the number of the order, or None when there is no board to move."""
        if not self.seen or self.virtual:
            return None
        self.count += 1
        self.last = {"id": self.count, "state": "sending"}
        try:
            if not self.ready.is_set():
                raise queue.Full
            self.orders.put_nowait((time.monotonic(), self.count))
        except queue.Full:
            self._mark(self.count, "failed")
        return self.count

    def _mark(self, n, state):
        if self.last and self.last["id"] == n:
            self.last = {"id": n, "state": state}

    def _ports(self, comports):
        if self.port.lower() != "auto":
            return [self.port]
        return [p.device for p in comports() if p.vid in BOARDS]

    def _ask(self, usb, word, answer, timeout=1.0):
        usb.write(word)
        until = time.monotonic() + timeout
        while time.monotonic() < until and not self.stop.is_set():
            if usb.readline().strip() == answer:
                return
        raise OSError(f"no {answer.decode()} from the board")

    def _run(self, open_port, comports):
        told = None
        while not self.stop.is_set():
            for device in self._ports(comports):
                try:
                    with open_port(device, 9600, timeout=.15, write_timeout=.4) as usb:
                        self._serve(usb, device)
                except (OSError, ValueError) as e:              # serial.SerialException is an OSError
                    if str(e) != told and not self.stop.is_set():
                        told = str(e)
                        print(f"Barrier {device}: {e}", flush=True)
                finally:
                    self.ready.clear()
                    while not self.orders.empty():
                        self._mark(self.orders.get_nowait()[1], "failed")
                if self.stop.is_set():
                    return
            self.stop.wait(2)

    def _serve(self, usb, device):
        if self.stop.wait(2):                                   # opening the port restarts the UNO
            return
        usb.reset_input_buffer()
        self._ask(usb, b"?", HELLO)
        self.device, self.seen = device, True
        self.ready.set()
        print(f"Barrier: connected on {device}", flush=True)
        while not self.stop.is_set():
            try:
                asked, n = self.orders.get(timeout=1)
            except queue.Empty:
                self._ask(usb, b"?", HELLO)                     # is it still there?
                continue
            if time.monotonic() - asked > TOO_LATE_S:
                self._mark(n, "failed")
                continue
            try:
                self._ask(usb, b"1", OK)
            except (OSError, ValueError):
                self.ready.clear()                              # first of all: no new order for a dead connection
                self._mark(n, "failed")
                raise
            self._mark(n, "ack")
