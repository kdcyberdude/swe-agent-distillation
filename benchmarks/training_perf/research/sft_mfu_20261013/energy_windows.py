"""Bracketed NVML cumulative-board-energy samples and conservative window bounds."""
import json
from pathlib import Path
import threading
import time


class Sampler:
    def __init__(self, path, uuids, *, period=.1):
        import pynvml as nv
        nv.nvmlInit()
        self.nv = nv
        self.handles = {uuid: nv.nvmlDeviceGetHandleByUUID(uuid) for uuid in uuids}
        self.path, self.period = Path(path), period
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            with self.path.open("x") as stream:
                while True:
                    for uuid, handle in self.handles.items():
                        before = time.monotonic_ns()
                        try:
                            value = self.nv.nvmlDeviceGetTotalEnergyConsumption(handle)
                            error = None
                        except self.nv.NVMLError as exception:
                            value, error = None, str(exception)
                        after = time.monotonic_ns()
                        stream.write(json.dumps(dict(uuid=uuid, before_ns=before, after_ns=after,
                                                     millijoules=value, error=error)) + "\n")
                    stream.flush()
                    if self.stop.wait(self.period):
                        break
        except BaseException as exception:
            self.error = repr(exception)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive() or self.error:
            raise RuntimeError("Energy sampler did not close successfully: " + str(self.error))


def energy_bounds(samples, start_ns, end_ns):
    """No interpolation: enclose each boundary using certainly earlier/later queries."""
    if end_ns <= start_ns:
        raise ValueError("Energy window must have positive duration")
    if not samples or any(row.get("error") or type(row.get("millijoules")) is not int
                          or row["millijoules"] < 0 or row["before_ns"] > row["after_ns"] for row in samples):
        raise ValueError("Missing or invalid cumulative energy query")
    if any(a["after_ns"] > b["before_ns"] or a["millijoules"] > b["millijoules"]
           for a, b in zip(samples, samples[1:])):
        raise ValueError("Cumulative energy timeline reset or query order changed")

    def boundary(at):
        before = [row for row in samples if row["after_ns"] <= at]
        after = [row for row in samples if row["before_ns"] >= at]
        if not before or not after:
            raise ValueError("Energy queries do not enclose the requested boundary")
        return before[-1], after[0]

    a, b = boundary(start_ns), boundary(end_ns)
    relevant = [row for row in samples if row["before_ns"] >= a[0]["before_ns"]
                and row["after_ns"] <= b[1]["after_ns"]]
    gap = max((y["after_ns"] - x["before_ns"] for x, y in zip(relevant, relevant[1:])), default=0)
    if gap > 2_000_000_000:
        raise ValueError("Energy query coverage has a gap longer than two seconds")
    lower = max(0, b[0]["millijoules"] - a[1]["millijoules"]) / 1000
    upper = (b[1]["millijoules"] - a[0]["millijoules"]) / 1000
    seconds = (end_ns - start_ns) / 1e9
    return dict(start_ns=start_ns, end_ns=end_ns, seconds=seconds,
                joules_lower=lower, joules_upper=upper, watts_lower=lower / seconds,
                watts_upper=upper / seconds, start_boundary_queries=a, end_boundary_queries=b,
                maximum_query_gap_ns=gap)


def readout(path, uuids, start_ns, *, end_ns=None):
    timelines = {uuid: [] for uuid in uuids}
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["uuid"] not in timelines:
                raise ValueError("Energy source contains an unexpected GPU")
            timelines[row["uuid"]].append(row)
    windows = []
    for index in ([None] if end_ns is not None else [None, *range(10)]):
        start = start_ns if index is None else start_ns + index * 60_000_000_000
        end = end_ns if end_ns is not None else start + (600 if index is None else 60) * 1_000_000_000
        per_gpu = {uuid: energy_bounds(rows, start, end) for uuid, rows in timelines.items()}
        windows.append(dict(index=index, start_ns=start, end_ns=end, per_gpu=per_gpu,
                            **{key: sum(row[key] for row in per_gpu.values())
                               for key in ("joules_lower", "joules_upper", "watts_lower", "watts_upper")}))
    return dict(method="Conservative monotone bounds from bracketed NVML cumulative energy queries",
                source=str(path), period_seconds=.1, windows=windows,
                scope="Allocated six GPU boards including waits; excludes CPU/RAM/PSU. API-time envelopes; no interpolation or idle subtraction.")
