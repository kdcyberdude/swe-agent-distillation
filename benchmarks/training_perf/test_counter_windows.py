"""Exercise counter epochs, setup exclusion and multi-export GPU inventory."""
from datetime import datetime, timezone
import json
import sqlite3

from counter_windows import timed_counters, NAMES


def test_session_epochs_and_inventory(tmp_path):
    epoch = 1700000000000000000
    stamp = lambda seconds: datetime.fromtimestamp(epoch / 1e9 + seconds, timezone.utc).isoformat()
    capture = tmp_path / "hardware-metrics"
    capture.mkdir()
    uuids = ["GPU-a", "GPU-b"]
    result = {"world_size": 2, "uuids": uuids, "per_rank": [
        {"rows": [{"warmup": True}, {"started_utc": stamp(1.5), "ended_utc": stamp(2.5)}]} for _ in uuids]}
    (tmp_path / "result.json").write_text(json.dumps(result))
    exports = {}
    for group, gpu, shift in [("5090", 0, 0), ("4090", 2, .5)]:
        path = capture / (group + ".sqlite")
        with sqlite3.connect(path) as db:
            db.executescript("CREATE TABLE TARGET_INFO_SESSION_START_TIME(utcEpochNs INTEGER);"
                             "CREATE TABLE TARGET_INFO_GPU(id INTEGER,uuid TEXT);"
                             "CREATE TABLE TARGET_INFO_GPU_METRICS(typeId INTEGER,metricId INTEGER,metricName TEXT);"
                             "CREATE TABLE GPU_METRICS(typeId INTEGER,metricId INTEGER,timestamp INTEGER,value INTEGER);")
            db.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES(?)", (epoch + int(shift * 1e9),))
            # Both exports describe every GPU, although each collected just one.
            db.executemany("INSERT INTO TARGET_INFO_GPU VALUES(?,?)", [(0, "a"), (2, "b"), (6, "excluded")])
            for metric, name in enumerate(NAMES.values()):
                db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES(?,?,?)", (0x100 + gpu, metric, name))
                db.executemany("INSERT INTO GPU_METRICS VALUES(?,?,?,?)", [(0x100 + gpu, metric, int((t - shift) * 1e9), v)
                    for t, v in [(1., 99), (1.5, 20), (2., 30), (2.5, 40), (3., 99)]])
        exports[group] = {"path": str(path)}
    (capture / "summary.json").write_text(json.dumps({"exports": exports, "receipt": {"groups": {"5090": ["0"], "4090": ["2"]}}}))
    report = timed_counters(tmp_path)
    assert [g["physical_gpu"] for g in report["per_gpu"]] == [0, 2]
    for gpu in report["per_gpu"]:
        for metric in gpu["metrics"].values():
            assert metric["mean"] == 30
            assert metric["samples"] == 3
            assert metric["per_step_sampling"][0]["first_offset_seconds"] == 0
            assert metric["per_step_sampling"][0]["last_offset_seconds"] == 0
