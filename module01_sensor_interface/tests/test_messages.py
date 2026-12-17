import json
import os

import pytest

from communication.message_parser import MessageParser, SequenceTracker, add_crc, load_sensor_config
from main import run_simulation
from sensors.sensor_interface import SensorInterface
from simulation.sensor_simulator import CameraSimulator, FaultProfile, SensorSimulator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def cfg():
    return load_sensor_config(os.path.join(ROOT, "config", "sensors.yaml"))


@pytest.fixture()
def parser(cfg):
    return MessageParser(cfg)


def stm32(**over):
    m = {"device": "STM32", "sequence": 42, "timestamp_ms": 12500,
         "encoders": {"front_left": 120, "front_right": 118, "rear_left": 121, "rear_right": 119},
         "imu": {"accel_x": 0.12, "accel_y": 0.03, "accel_z": 9.81, "gyro_x": 0.0, "gyro_y": 0.01, "gyro_z": 0.02},
         "ultrasonic_cm": {"sensor_%02d" % i: 150.0 for i in range(1, 9)}, "valid": True}
    m.update(over)
    return m


def arduino(**over):
    m = {"device": "ARDUINO", "sequence": 42, "timestamp_ms": 12500,
         "ultrasonic_cm": {"sensor_%02d" % i: 150.0 for i in range(9, 13)}, "valid": True}
    m.update(over)
    return m


def line(m):
    return json.dumps(m)


# ---------------------------------------------------------------- valid messages
def test_stm32_message_parsed(parser):
    r = parser.parse_line(line(stm32()), rx_time_s=5.0)
    assert r.ok and r.message.device == "STM32"
    assert r.message.encoders["rear_right"] == 119
    assert r.message.imu["accel_z"] == 9.81
    assert r.message.rx_time_s == 5.0 and r.message.timestamp_ms == 12500


def test_arduino_message_parsed(parser):
    r = parser.parse_line(line(arduino()))
    assert r.ok and r.message.device == "ARDUINO"
    assert set(r.message.ultrasonic_cm) == {"sensor_09", "sensor_10", "sensor_11", "sensor_12"}


def test_bytes_input_and_whitespace(parser):
    assert parser.parse_line((line(arduino()) + "\r\n").encode()).ok


def test_no_return_is_none_not_obstacle(parser):
    m = arduino()
    m["ultrasonic_cm"]["sensor_09"] = None
    r = parser.parse_line(line(m))
    assert r.ok and r.message.ultrasonic_cm["sensor_09"] is None


def test_out_of_range_ultrasonic_becomes_none(parser):
    m = arduino()
    m["ultrasonic_cm"]["sensor_10"] = 9999
    r = parser.parse_line(line(m))
    assert r.ok and r.message.ultrasonic_cm["sensor_10"] is None and r.message.warnings


# ---------------------------------------------------------------- malformed input
@pytest.mark.parametrize("bad", [
    "", "   ", "not json", '{"device": "STM32", "sequence": 4',          # incomplete
    "[1,2,3]", '"text"', "null", "{}",
    '{"device":"STM32","sequence":1,"timestamp_ms":1,"valid":true}',    # missing sections
])
def test_malformed_rejected_safely(parser, bad):
    r = parser.parse_line(bad)
    assert not r.ok and r.error


def test_binary_garbage_rejected(parser):
    assert not parser.parse_line(b"\xff\xfe\x00\x01").ok


@pytest.mark.parametrize("over", [
    {"device": "UNKNOWN"}, {"sequence": -1}, {"sequence": "7"}, {"sequence": True},
    {"timestamp_ms": 1.5}, {"valid": "yes"}, {"protocol_version": 99},
])
def test_bad_header_fields_rejected(parser, over):
    assert not parser.parse_line(line(arduino(**over))).ok


def test_wrong_ultrasonic_ids_for_device_rejected(parser):
    assert not parser.parse_line(line(arduino(ultrasonic_cm={"sensor_01": 100}))).ok


def test_bad_values_rejected(parser):
    m = stm32()
    m["encoders"]["front_left"] = "x"
    assert not parser.parse_line(line(m)).ok
    m = stm32()
    m["imu"]["accel_x"] = 1e9
    assert not parser.parse_line(line(m)).ok
    assert not parser.parse_line(line(stm32()).replace("9.81", "NaN")).ok


def test_oversized_line_rejected(parser):
    assert not parser.parse_line("x" * 10000).ok


# ---------------------------------------------------------------- CRC
def test_crc_good_and_bad(parser):
    good = add_crc(line(arduino()))
    assert parser.parse_line(good).ok
    bad = good.replace("150.0", "151.0", 1)
    r = parser.parse_line(bad)
    assert not r.ok and "CRC" in r.error


def test_crc_required_mode(cfg):
    strict = MessageParser(dict(cfg, require_crc=True))
    assert not strict.parse_line(line(arduino())).ok
    assert strict.parse_line(add_crc(line(arduino()))).ok


# ---------------------------------------------------------------- sequence tracking
def test_sequence_tracker():
    t = SequenceTracker()
    assert t.update("STM32", 1) == "first"
    assert t.update("STM32", 2) == "ok"
    assert t.update("STM32", 5) == "dropped" and t.dropped["STM32"] == 2
    assert t.update("STM32", 5) == "duplicate"
    assert t.update("STM32", 3) == "out_of_order"
    assert t.update("ARDUINO", 10) == "first"          # devices tracked independently


def test_sequence_wraparound():
    t = SequenceTracker()
    t.update("STM32", 2 ** 32 - 1)
    assert t.update("STM32", 0) == "ok"


# ---------------------------------------------------------------- simulation
def test_simulator_covers_all_channels(cfg, parser):
    sim = SensorSimulator(cfg, seed=1)
    ids, encs, imu = set(), set(), set()
    for _, dev, ln in sim.run(2.0):
        r = parser.parse_line(ln)
        assert r.ok, r.error
        if r.message.ultrasonic_cm:
            ids |= set(r.message.ultrasonic_cm)
        if r.message.encoders:
            encs |= set(r.message.encoders)
        if r.message.imu:
            imu |= set(r.message.imu)
    assert ids == {"sensor_%02d" % i for i in range(1, 13)}
    assert len(encs) == 4 and len(imu) == 6


def test_encoder_channels_update_independently(cfg, parser):
    sim = SensorSimulator(cfg, seed=2)
    first = last = None
    for _, dev, ln in sim.run(1.0):
        m = parser.parse_line(ln).message
        if m.encoders:
            first = first or m.encoders
            last = m.encoders
    deltas = {k: last[k] - first[k] for k in first}
    assert all(d > 0 for d in deltas.values()) and len(set(deltas.values())) > 1


def test_simulated_no_return_cases_present(cfg, parser):
    sim = SensorSimulator(cfg, seed=3, no_return_prob=0.2)
    nones = 0
    for _, dev, ln in sim.run(2.0):
        m = parser.parse_line(ln).message
        if m.ultrasonic_cm:
            nones += sum(v is None for v in m.ultrasonic_cm.values())
    assert nones > 0


def test_faults_are_detected_not_crashing(cfg, tmp_path):
    f = FaultProfile(0.1, 0.1, 0.1, 0.1, 0.05)
    s = run_simulation(cfg, str(tmp_path), duration_s=10, seed=5, faults=f)
    assert s["rejected"] > 0 and sum(s["dropped"].values()) > 0 and sum(s["duplicates"].values()) > 0
    assert s["accepted"] > 0


def test_clean_run_end_to_end(cfg, tmp_path):
    s = run_simulation(cfg, str(tmp_path), duration_s=5, seed=0)
    assert s["rejected"] == 0 and s["devices_seen"] == {"STM32", "ARDUINO"}
    assert len(s["ultrasonic_ids_seen"]) == 12
    assert s["camera_frames"] > 0


def test_logger_saves_raw_and_parsed(cfg, tmp_path):
    s = run_simulation(cfg, str(tmp_path), duration_s=2, seed=0)
    raw, parsed = s["logs"]
    raw_lines = [json.loads(x) for x in open(raw)]
    parsed_lines = [json.loads(x) for x in open(parsed)]
    assert len(raw_lines) == s["lines"] and len(parsed_lines) == s["accepted"]
    assert {"rx_time_s", "timestamp_ms"} <= set(parsed_lines[0])   # receive time and source time both kept


# ---------------------------------------------------------------- interface and cameras
def test_interface_marks_invalid_and_stale(cfg, parser):
    now = {"t": 0.0}
    iface = SensorInterface(cfg, clock=lambda: now["t"])
    iface.update(parser.parse_line(line(arduino()), rx_time_s=0.0).message)
    snap = iface.snapshot()
    assert snap["ultrasonic_cm"]["sensor_09"] == 150.0 and snap["ultrasonic_cm"]["sensor_01"] is None
    now["t"] = 2.0
    snap = iface.snapshot()
    assert snap["ultrasonic_cm"]["sensor_09"] is None and snap["status"]["ARDUINO"]["stale"]
    iface.update(parser.parse_line(line(arduino(valid=False)), rx_time_s=2.0).message)
    assert iface.snapshot()["status"]["ARDUINO"]["valid"] is False


def test_four_camera_sources_with_timestamps():
    cams = CameraSimulator(count=4)
    frames = cams.read_all(1.0)
    assert [f.camera_id for f in frames] == ["cam_0", "cam_1", "cam_2", "cam_3"]
    assert len({f.capture_time_s for f in frames}) == 4        # independent capture timestamps
    assert all(f.frame.shape == (240, 320, 3) for f in frames)
