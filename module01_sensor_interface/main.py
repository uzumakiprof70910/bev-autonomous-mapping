"""Module 01 runner: simulated sensors -> parser -> validation -> sensor interface -> logs.

    python main.py                       # 10 s simulation, clean data
    python main.py --faults              # add dropped, corrupted, duplicated and bad messages
    python main.py --duration 30 --seed 3 --realtime
"""
import argparse
import os
import time

from communication.data_logger import DataLogger
from communication.message_parser import MessageParser, SequenceTracker, load_sensor_config
from sensors.sensor_interface import SensorInterface
from simulation.sensor_simulator import CameraSimulator, FaultProfile, SensorSimulator

HERE = os.path.dirname(os.path.abspath(__file__))


def run_simulation(cfg, log_dir, duration_s=10.0, seed=0, faults=None, realtime=False, use_crc=True):
    parser = MessageParser(cfg)
    tracker = SequenceTracker()
    sim = SensorSimulator(cfg, seed=seed, faults=faults, use_crc=use_crc)
    cc = cfg["cameras"]
    cams = CameraSimulator(cc["count"], cc["width"], cc["height"], cc["fps"], cc.get("recorded_videos"), seed)
    clock = {"t": 0.0}
    iface = SensorInterface(cfg, clock=lambda: clock["t"])

    stats = {"lines": 0, "accepted": 0, "rejected": 0, "errors": {}, "ultrasonic_ids_seen": set(),
             "devices_seen": set(), "camera_frames": 0}
    next_cam = 0.0
    with DataLogger(log_dir) as log:
        for t, device, line in sim.run(duration_s):
            clock["t"] = t
            if realtime:
                time.sleep(1.0 / sim.rate_hz / 2)
            stats["lines"] += 1
            res = parser.parse_line(line, rx_time_s=t)
            log.log_raw(t, device, line, res.ok, res.error)
            if not res.ok:
                stats["rejected"] += 1
                stats["errors"][res.error] = stats["errors"].get(res.error, 0) + 1
                continue
            msg = res.message
            tracker.update(msg.device, msg.sequence)
            stats["accepted"] += 1
            stats["devices_seen"].add(msg.device)
            if msg.ultrasonic_cm:
                stats["ultrasonic_ids_seen"].update(msg.ultrasonic_cm)
            log.log_parsed(msg)
            iface.update(msg)
            while next_cam <= t:                      # cameras run at their own rate
                for f in cams.read_all(next_cam):
                    iface.update_camera(f)
                    stats["camera_frames"] += 1
                next_cam += 1.0 / cc["fps"]
        paths = (log.raw_path, log.parsed_path)
    stats.update(dropped=dict(tracker.dropped), duplicates=dict(tracker.duplicates),
                 out_of_order=dict(tracker.out_of_order), snapshot=iface.snapshot(), logs=paths)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--faults", action="store_true", help="inject dropped/corrupt/duplicate/bad messages")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--log-dir", default=os.path.join(HERE, "logs"))
    a = ap.parse_args()
    cfg = load_sensor_config(os.path.join(HERE, "config", "sensors.yaml"))
    faults = FaultProfile(0.05, 0.05, 0.03, 0.03, 0.02) if a.faults else None
    s = run_simulation(cfg, a.log_dir, a.duration, a.seed, faults, a.realtime)
    all_us = {x for c in cfg["controllers"].values() for x in c["ultrasonic"]}
    print("lines received      :", s["lines"])
    print("accepted / rejected :", s["accepted"], "/", s["rejected"])
    for e, n in sorted(s["errors"].items()):
        print("   rejected -", e, ":", n)
    print("dropped messages    :", s["dropped"], " duplicates:", s["duplicates"])
    print("devices seen        :", sorted(s["devices_seen"]))
    print("ultrasonic IDs seen : %d of %d" % (len(s["ultrasonic_ids_seen"] & all_us), len(all_us)))
    print("camera frames       :", s["camera_frames"])
    print("raw log             :", s["logs"][0])
    print("parsed log          :", s["logs"][1])


if __name__ == "__main__":
    main()
