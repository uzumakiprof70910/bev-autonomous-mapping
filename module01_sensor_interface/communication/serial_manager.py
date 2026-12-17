"""USB serial handling. NOT yet tested on real hardware (Module 01 is simulation-first).

Devices are identified by the "device" field in the messages they send, not by COM port name,
because Windows assigns COM numbers dynamically.
"""
import queue
import threading
import time


def list_ports():
    from serial.tools import list_ports as lp
    return [(p.device, p.description, p.vid, p.pid) for p in lp.comports()]


def discover_devices(parser, baud=115200, probe_s=2.0, ports=None):
    """Open each port, listen briefly, and map device name -> port from valid messages."""
    import serial
    found = {}
    for port in (ports or [p[0] for p in list_ports()]):
        try:
            with serial.Serial(port, baud, timeout=0.2) as s:
                end = time.time() + probe_s
                while time.time() < end:
                    line = s.readline()
                    if not line:
                        continue
                    res = parser.parse_line(line)
                    if res.ok:
                        found[res.message.device] = port
                        break
        except (OSError, serial.SerialException):
            continue
    return found


class SerialReader(threading.Thread):
    """Reads lines from one port and puts (device_hint, rx_time_s, line_bytes) on a queue."""

    def __init__(self, port, baud, out_queue, name_hint):
        super().__init__(daemon=True)
        self.port, self.baud, self.q, self.hint = port, baud, out_queue, name_hint
        self._halt = threading.Event()

    def run(self):
        import serial
        while not self._halt.is_set():
            try:
                with serial.Serial(self.port, self.baud, timeout=0.2) as s:
                    while not self._halt.is_set():
                        line = s.readline()
                        if line:
                            self.q.put((self.hint, time.time(), line))
            except (OSError, serial.SerialException):
                time.sleep(1.0)          # unplugged: retry

    def stop(self):
        self._halt.set()


class SerialManager:
    def __init__(self, device_ports, baud=115200):
        self.q = queue.Queue()
        self.readers = [SerialReader(p, baud, self.q, d) for d, p in device_ports.items()]

    def start(self):
        for r in self.readers:
            r.start()

    def stop(self):
        for r in self.readers:
            r.stop()

    def get(self, timeout=0.5):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None
