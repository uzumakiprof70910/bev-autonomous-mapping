"""Common sensor interface: one consistent view of the latest data for later modules."""
import time

from communication.message_parser import SensorMessage


class SensorInterface:
    def __init__(self, cfg, clock=time.time):
        self.cfg = cfg
        self.clock = clock
        self.stale_after_s = float(cfg.get("stale_after_s", 0.5))
        self.all_ultrasonic = [s for c in cfg["controllers"].values() for s in c["ultrasonic"]]
        self._encoders = None
        self._imu = None
        self._ultrasonic = {s: None for s in self.all_ultrasonic}
        self._status = {}          # device -> dict
        self._cameras = {}         # camera_id -> dict

    def update(self, msg: SensorMessage):
        self._status[msg.device] = {"rx_time_s": msg.rx_time_s, "source_ms": msg.timestamp_ms,
                                    "sequence": msg.sequence, "valid": msg.valid}
        if not msg.valid:        # controller says the readings are unusable: keep the old values, flag as invalid
            return
        if msg.encoders is not None:
            self._encoders = (dict(msg.encoders), msg.rx_time_s)
        if msg.imu is not None:
            self._imu = (dict(msg.imu), msg.rx_time_s)
        if msg.ultrasonic_cm is not None:
            for k, v in msg.ultrasonic_cm.items():
                self._ultrasonic[k] = (v, msg.rx_time_s)

    def update_camera(self, cam_frame):
        self._cameras[cam_frame.camera_id] = {"capture_time_s": cam_frame.capture_time_s,
                                              "frame": cam_frame.frame}

    def snapshot(self, now=None):
        now = self.clock() if now is None else now
        stale = lambda t: (now - t) > self.stale_after_s

        def fresh(item):
            return None if item is None or stale(item[1]) else item[0]

        us = {}
        for k, item in self._ultrasonic.items():
            us[k] = None if item is None or item[0] is None or stale(item[1]) else item[0]
        status = {}
        for dev, s in self._status.items():
            status[dev] = {"age_s": now - s["rx_time_s"], "stale": stale(s["rx_time_s"]),
                           "valid": s["valid"], "sequence": s["sequence"]}
        cams = {cid: {"capture_time_s": c["capture_time_s"], "age_s": now - c["capture_time_s"]}
                for cid, c in self._cameras.items()}
        return {"time_s": now, "encoders": fresh(self._encoders), "imu": fresh(self._imu),
                "ultrasonic_cm": us,      # None = no return, invalid or stale: never treat as an obstacle
                "status": status, "cameras": cams}
