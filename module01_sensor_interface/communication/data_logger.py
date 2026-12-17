"""Writes raw lines and parsed data to logs/ as JSON lines."""
import json
import os
import time


class DataLogger:
    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.raw_path = os.path.join(log_dir, "raw_%s.jsonl" % stamp)
        self.parsed_path = os.path.join(log_dir, "parsed_%s.jsonl" % stamp)
        self._raw = open(self.raw_path, "w", encoding="utf-8")
        self._parsed = open(self.parsed_path, "w", encoding="utf-8")

    def log_raw(self, rx_time_s, source, line, ok, error=None):
        self._raw.write(json.dumps({"rx_time_s": rx_time_s, "source": source, "raw": line,
                                    "ok": ok, "error": error}) + "\n")

    def log_parsed(self, msg):
        self._parsed.write(json.dumps(msg.to_dict()) + "\n")

    def close(self):
        self._raw.close()
        self._parsed.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
