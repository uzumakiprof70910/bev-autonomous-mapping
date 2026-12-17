# BEV Custom Autonomous Mapping Engine - Module 01
Hardware communication and sensor interface. Python, no ROS 2, simulation first.

## Set up (PowerShell, from this folder)

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

## Run

    python main.py                 # 10 s simulation, clean data
    python main.py --faults        # adds dropped, corrupted, duplicated and bad messages
    python -m pytest               # automated tests

Logs go to `logs/` (`raw_*.jsonl` = every received line with its result, `parsed_*.jsonl` = accepted messages
with both the controller timestamp and the laptop receive time).

## Layout

| File | Purpose |
|---|---|
| `config/sensors.yaml` | controllers, sensor IDs and assignment, valid ranges, protocol version |
| `config/vehicle.yaml` | vehicle description (values not decided yet are marked TBD) |
| `communication/message_parser.py` | parses and validates lines, CRC check, sequence tracking |
| `communication/serial_manager.py` | USB serial discovery by device identity, reader threads (untested on hardware) |
| `communication/data_logger.py` | raw and parsed logging |
| `simulation/sensor_simulator.py` | simulated STM32, Arduino and four cameras, with fault injection |
| `sensors/sensor_interface.py` | one consistent snapshot of the latest data, with stale/invalid handling |
| `hardware/list_devices.py` | bench helper: list serial ports and camera indices |
| `tests/test_messages.py` | 37 tests |

## Protocol (version 1)

One JSON object per line. An optional CRC32 can follow the JSON text as `*1A2B3C4D` (hex CRC32 of the exact JSON text);
set `require_crc: true` in `sensors.yaml` once the firmware sends it. STM32 sends `encoders`, `imu` and `ultrasonic_cm`
(sensor_01 to sensor_08); the Arduino sends `ultrasonic_cm` (sensor_09 to sensor_12). A reading of `null` means no return.
Out-of-range readings become `null`; they are never treated as obstacles.

## Module 01 checklist status

All simulation-side items pass in `tests/`. Not yet verified, because they need hardware: real STM32 and Arduino links,
real camera modes and USB bandwidth, clock synchronization between controllers, and the electrical checks in section 11
of the document (3.3 V vs 5 V logic, encoder pin and interrupt capacity, sequential ultrasonic triggering, emergency stop).

## Assumptions to confirm

- 8 ultrasonic sensors on the STM32 and 4 on the Arduino (planning assumption from the document).
- Baud rate 115200 and ranges in `sensors.yaml` (ultrasonic 2-400 cm, IMU limits) are placeholders; set them from the datasheets.
- Laptop model, encoder counts per revolution and wheel diameter are TBD.
