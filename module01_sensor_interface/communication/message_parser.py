"""Parse and validate newline-delimited JSON messages from the controllers.

Wire format (one message per line):
    {"device": "...", ...}                      plain JSON line
    {"device": "...", ...}*1A2B3C4D             optional CRC32 (hex) of the JSON text

The parser never raises on bad input: it returns a ParseResult with ok=False and a reason.
"""
import json
import math
import re
import time
import zlib
from dataclasses import dataclass, field, asdict
from typing import Optional

import yaml

_CRC_RE = re.compile(r"\*([0-9A-Fa-f]{8})$")


def load_sensor_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def crc32_hex(text: str) -> str:
    return "%08X" % (zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF)


def add_crc(json_text: str) -> str:
    return json_text + "*" + crc32_hex(json_text)


@dataclass
class SensorMessage:
    device: str
    sequence: int
    timestamp_ms: int           # controller clock (source time)
    rx_time_s: float            # laptop clock when the line was received
    valid: bool
    protocol_version: Optional[int] = None
    firmware_version: Optional[str] = None
    encoders: Optional[dict] = None
    imu: Optional[dict] = None
    ultrasonic_cm: Optional[dict] = None   # sensor id -> cm, or None for no-return/invalid
    warnings: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class ParseResult:
    ok: bool
    message: Optional[SensorMessage] = None
    error: Optional[str] = None
    raw: str = ""


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


class MessageParser:
    def __init__(self, cfg):
        self.cfg = cfg
        self.encoder_names = list(cfg["encoders"])
        self.imu_fields = list(cfg["imu_fields"])
        self.controllers = cfg["controllers"]
        self.us_min = cfg["ultrasonic"]["min_cm"]
        self.us_max = cfg["ultrasonic"]["max_cm"]
        self.accel_max = cfg["imu_limits"]["accel_abs_max"]
        self.gyro_max = cfg["imu_limits"]["gyro_abs_max"]
        self.require_crc = bool(cfg.get("require_crc", False))
        self.max_line = int(cfg.get("max_line_bytes", 4096))
        self.protocol_version = cfg.get("protocol_version")

    # ------------------------------------------------------------------
    def parse_line(self, line, rx_time_s=None) -> ParseResult:
        rx = time.time() if rx_time_s is None else rx_time_s
        if isinstance(line, bytes):
            try:
                line = line.decode("utf-8")
            except UnicodeDecodeError:
                return ParseResult(False, error="not valid UTF-8", raw=repr(line)[:200])
        raw = line
        line = line.strip()
        if not line:
            return ParseResult(False, error="empty line", raw=raw)
        if len(line.encode("utf-8")) > self.max_line:
            return ParseResult(False, error="line too long", raw=raw[:200])

        m = _CRC_RE.search(line)
        if m:
            payload = line[: m.start()]
            if crc32_hex(payload) != m.group(1).upper():
                return ParseResult(False, error="CRC mismatch", raw=raw)
        else:
            payload = line
            if self.require_crc:
                return ParseResult(False, error="CRC missing", raw=raw)

        try:
            obj = json.loads(payload)
        except (json.JSONDecodeError, RecursionError):
            return ParseResult(False, error="malformed or incomplete JSON", raw=raw)
        if not isinstance(obj, dict):
            return ParseResult(False, error="JSON is not an object", raw=raw)
        try:
            msg = self._validate(obj, rx)
        except ValueError as e:
            return ParseResult(False, error=str(e), raw=raw)
        return ParseResult(True, message=msg, raw=raw)

    # ------------------------------------------------------------------
    def _validate(self, obj, rx) -> SensorMessage:
        device = obj.get("device")
        if device not in self.controllers:
            raise ValueError("unknown or missing device: %r" % (device,))
        seq = obj.get("sequence")
        if not _is_int(seq) or seq < 0:
            raise ValueError("sequence must be a non-negative integer")
        ts = obj.get("timestamp_ms")
        if not _is_int(ts) or ts < 0:
            raise ValueError("timestamp_ms must be a non-negative integer")
        valid = obj.get("valid")
        if not isinstance(valid, bool):
            raise ValueError("valid must be true or false")

        warnings = []
        pv = obj.get("protocol_version")
        if pv is not None and pv != self.protocol_version:
            raise ValueError("unsupported protocol_version %r" % (pv,))
        fw = obj.get("firmware_version")
        if fw is not None and not isinstance(fw, str):
            raise ValueError("firmware_version must be a string")

        provides = self.controllers[device]["provides"]
        for section in provides:
            if section not in obj:
                raise ValueError("missing section %r for %s" % (section, device))

        encoders = imu = us = None
        if "encoders" in provides:
            encoders = self._encoders(obj["encoders"])
        if "imu" in provides:
            imu = self._imu(obj["imu"])
        if "ultrasonic_cm" in provides:
            us = self._ultrasonic(device, obj["ultrasonic_cm"], warnings)
        for key in obj:
            if key in ("encoders", "imu", "ultrasonic_cm") and key not in provides:
                warnings.append("ignored unexpected section %r" % key)

        return SensorMessage(device=device, sequence=seq, timestamp_ms=ts, rx_time_s=rx, valid=valid,
                             protocol_version=pv, firmware_version=fw,
                             encoders=encoders, imu=imu, ultrasonic_cm=us, warnings=warnings)

    def _encoders(self, d):
        if not isinstance(d, dict) or set(d) != set(self.encoder_names):
            raise ValueError("encoders must contain exactly %s" % self.encoder_names)
        out = {}
        for k, v in d.items():
            if not _is_int(v) or abs(v) >= 2 ** 31:
                raise ValueError("encoder %s must be a 32-bit integer count" % k)
            out[k] = v
        return out

    def _imu(self, d):
        if not isinstance(d, dict) or set(d) != set(self.imu_fields):
            raise ValueError("imu must contain exactly %s" % self.imu_fields)
        out = {}
        for k, v in d.items():
            if not _is_num(v):
                raise ValueError("imu %s must be a finite number" % k)
            limit = self.accel_max if k.startswith("accel") else self.gyro_max
            if abs(v) > limit:
                raise ValueError("imu %s out of range" % k)
            out[k] = float(v)
        return out

    def _ultrasonic(self, device, d, warnings):
        assigned = self.controllers[device]["ultrasonic"]
        if not isinstance(d, dict) or set(d) != set(assigned):
            raise ValueError("ultrasonic_cm must contain exactly %s" % assigned)
        out = {}
        for k, v in d.items():
            if v is None:                     # no return: not an obstacle
                out[k] = None
            elif not _is_num(v):
                raise ValueError("ultrasonic %s must be a number or null" % k)
            elif v < self.us_min or v > self.us_max:
                out[k] = None                 # out of range: treat as invalid, never as an obstacle
                warnings.append("%s out of range (%s cm) set to None" % (k, v))
            else:
                out[k] = float(v)
        return out


class SequenceTracker:
    """Detects dropped, duplicated and out-of-order messages per device (32-bit wrap aware)."""
    MOD = 2 ** 32

    def __init__(self):
        self.last = {}
        self.dropped = {}
        self.duplicates = {}
        self.out_of_order = {}

    def update(self, device, seq):
        """Returns 'first', 'ok', 'dropped', 'duplicate' or 'out_of_order'."""
        for d in (self.dropped, self.duplicates, self.out_of_order):
            d.setdefault(device, 0)
        if device not in self.last:
            self.last[device] = seq
            return "first"
        delta = (seq - self.last[device]) % self.MOD
        if delta == 0:
            self.duplicates[device] += 1
            return "duplicate"
        if delta == 1:
            self.last[device] = seq
            return "ok"
        if delta < self.MOD // 2:
            self.dropped[device] += delta - 1
            self.last[device] = seq
            return "dropped"
        self.out_of_order[device] += 1
        return "out_of_order"
