"""Simulated controllers and cameras that use the same schema as the future firmware."""
import json
import random
from dataclasses import dataclass

import numpy as np

from communication.message_parser import add_crc


@dataclass
class FaultProfile:
    drop_prob: float = 0.0        # message never arrives (sequence gap)
    corrupt_prob: float = 0.0     # characters damaged or line truncated
    duplicate_prob: float = 0.0   # same line delivered twice
    bad_value_prob: float = 0.0   # a field gets an impossible value
    invalid_flag_prob: float = 0.0  # controller reports valid=false


class SensorSimulator:
    """Produces text lines for the STM32 and Arduino, exactly as they would arrive over USB serial."""

    def __init__(self, cfg, rate_hz=20.0, seed=0, faults=None, use_crc=True,
                 no_return_prob=0.03, start_ms=12000):
        self.cfg = cfg
        self.rate_hz = rate_hz
        self.rng = random.Random(seed)
        self.faults = faults or FaultProfile()
        self.use_crc = use_crc
        self.no_return_prob = no_return_prob
        self.dt_ms = 1000.0 / rate_hz
        self.start_ms = start_ms
        self.seq = {dev: 0 for dev in cfg["controllers"]}
        self.enc = {n: 0.0 for n in cfg["encoders"]}
        self.step_index = 0
        self.us_phase = {s: self.rng.uniform(0, 6.28)
                         for c in cfg["controllers"].values() for s in c["ultrasonic"]}

    # -------------------------------------------------------------- payloads
    def _payload(self, device, t_ms):
        c = self.cfg["controllers"][device]
        msg = {"device": device, "sequence": self.seq[device], "timestamp_ms": int(t_ms),
               "protocol_version": self.cfg["protocol_version"], "firmware_version": "sim-0.1"}
        r = self.rng
        if "encoders" in c["provides"]:
            speeds = {"front_left": 6.0, "front_right": 5.8, "rear_left": 6.1, "rear_right": 5.9}  # counts/step
            for n in self.enc:
                self.enc[n] += speeds.get(n, 6.0) + r.gauss(0, 0.3)
            msg["encoders"] = {n: int(v) for n, v in self.enc.items()}
        if "imu" in c["provides"]:
            msg["imu"] = {"accel_x": round(r.gauss(0.1, 0.05), 3), "accel_y": round(r.gauss(0.0, 0.05), 3),
                          "accel_z": round(r.gauss(9.81, 0.05), 3), "gyro_x": round(r.gauss(0, 0.01), 4),
                          "gyro_y": round(r.gauss(0, 0.01), 4), "gyro_z": round(r.gauss(0.02, 0.01), 4)}
        if "ultrasonic_cm" in c["provides"]:
            us = {}
            for s in c["ultrasonic"]:
                if r.random() < self.no_return_prob:
                    us[s] = None
                else:
                    us[s] = round(150 + 80 * np.sin(self.us_phase[s] + 0.1 * self.step_index) + r.gauss(0, 2), 1)
            msg["ultrasonic_cm"] = us
        msg["valid"] = not (r.random() < self.faults.invalid_flag_prob)
        return msg

    def _bad_value(self, msg):
        for key in ("encoders", "imu", "ultrasonic_cm"):
            if key in msg:
                k = self.rng.choice(list(msg[key]))
                msg[key][k] = "oops" if self.rng.random() < 0.5 else 1e9
                return

    def _corrupt(self, line):
        if self.rng.random() < 0.5:
            return line[: self.rng.randint(5, max(6, len(line) - 5))]      # truncated
        i = self.rng.randrange(len(line))
        return line[:i] + self.rng.choice("#@!~") + line[i + 1:]           # damaged character

    # -------------------------------------------------------------- stepping
    def step(self):
        """One sample period. Returns a list of (device, line) as delivered to the laptop."""
        t_ms = self.start_ms + self.step_index * self.dt_ms
        out = []
        for device in self.cfg["controllers"]:
            msg = self._payload(device, t_ms)
            self.seq[device] += 1
            if self.rng.random() < self.faults.drop_prob:
                continue
            if self.rng.random() < self.faults.bad_value_prob:
                self._bad_value(msg)
            text = json.dumps(msg, separators=(",", ":"))
            line = add_crc(text) if self.use_crc else text
            if self.rng.random() < self.faults.corrupt_prob:
                line = self._corrupt(line)
            out.append((device, line))
            if self.rng.random() < self.faults.duplicate_prob:
                out.append((device, line))
        self.step_index += 1
        return out

    def run(self, duration_s):
        """Yields (sim_time_s, device, line) for the given simulated duration."""
        for _ in range(int(duration_s * self.rate_hz)):
            t = self.step_index / self.rate_hz
            for device, line in self.step():
                yield t, device, line


@dataclass
class CameraFrame:
    camera_id: str
    capture_time_s: float
    frame: np.ndarray            # BGR uint8


class CameraSimulator:
    """Four generated camera sources (or recorded videos), each with its own capture timestamp."""

    def __init__(self, count=4, width=320, height=240, fps=15, videos=None, seed=0):
        self.count, self.w, self.h, self.fps = count, width, height, fps
        self.rng = random.Random(seed)
        self.offsets = [self.rng.uniform(0, 0.02) for _ in range(count)]  # sources are not synchronized
        self.caps = None
        if videos:
            import cv2
            self.caps = [cv2.VideoCapture(v) for v in videos[:count]]

    def ids(self):
        return ["cam_%d" % i for i in range(self.count)]

    def read_all(self, t_s):
        frames = []
        for i in range(self.count):
            ts = t_s + self.offsets[i]
            frame = None
            if self.caps is not None:
                ok, f = self.caps[i].read()
                if ok:
                    import cv2
                    frame = cv2.resize(f, (self.w, self.h))
            if frame is None:
                frame = self._generated(i, ts)
            frames.append(CameraFrame("cam_%d" % i, ts, frame))
        return frames

    def _generated(self, i, ts):
        img = np.zeros((self.h, self.w, 3), np.uint8)
        img[..., i % 3] = np.linspace(40, 200, self.w, dtype=np.uint8)[None, :]
        x = int((ts * 60 + i * 40) % (self.w - 30))
        img[100:130, x:x + 30] = 255
        return img
