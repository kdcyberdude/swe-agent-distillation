"""One read-only NVML capability pass; no CUDA context or training measurement."""
import argparse
import ctypes as C
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
AP = HERE / "sft31-current-attention-centered-BF16-training-resume-20261010-admitted-short-v1.json"
HEADER = Path("/usr/local/cuda-13/include/nvml.h")


def pin(path):
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    uuids = json.loads(AP.read_text())["GPU_UUIDs"]
    if len(uuids) != 6 or len(set(uuids)) != 6 or "GPU-de4ab831-1ea8-9d1b-1077-336952bb134c" in uuids:
        raise ValueError("Exactly six canonical training UUIDs, GPU6 excluded")
    api = C.CDLL("libnvidia-ml.so.1")
    api.nvmlInit_v2.restype = C.c_int
    api.nvmlDeviceGetHandleByUUID.argtypes = [C.c_char_p, C.POINTER(C.c_void_p)]
    api.nvmlDeviceGetHandleByUUID.restype = C.c_int
    api.nvmlDeviceGetPcieThroughput.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_uint)]
    api.nvmlDeviceGetPcieThroughput.restype = C.c_int
    for name in ("nvmlDeviceGetCurrPcieLinkGeneration", "nvmlDeviceGetCurrPcieLinkWidth"):
        function = getattr(api, name)
        function.argtypes, function.restype = [C.c_void_p, C.POINTER(C.c_uint)], C.c_int
    if api.nvmlInit_v2() != 0: raise RuntimeError("Read-only NVML initialization failed")
    began = time.monotonic(); rows = []
    try:
        for uuid in uuids:
            handle = C.c_void_p()
            code = api.nvmlDeviceGetHandleByUUID(uuid.encode(), C.byref(handle))
            row = {"UUID": uuid, "handle_return_code": code, "queries": {}}
            if code == 0:
                for label, name, counter in (
                    ("TX_KB_per_second", "nvmlDeviceGetPcieThroughput", 0),
                    ("RX_KB_per_second", "nvmlDeviceGetPcieThroughput", 1),
                    ("current_generation", "nvmlDeviceGetCurrPcieLinkGeneration", None),
                    ("current_width", "nvmlDeviceGetCurrPcieLinkWidth", None)):
                    value = C.c_uint(); before = time.monotonic_ns()
                    call_args = [handle] + ([] if counter is None else [counter]) + [C.byref(value)]
                    returned = getattr(api, name)(*call_args)
                    row["queries"][label] = {"return_code": returned,
                        "value": value.value if returned == 0 else None,
                        "query_before_ns": before, "query_after_ns": time.monotonic_ns()}
            rows.append(row)
    finally:
        shutdown = api.nvmlShutdown()
    report = {"utc": datetime.now(timezone.utc).isoformat(), "records": rows,
        "wall_seconds": time.monotonic() - began, "NVML_shutdown_return_code": shutdown,
        "source": pin(Path(__file__).resolve()), "header": pin(HEADER), "allocation_source": pin(AP),
        "scope": "Read-only API support and sequential instantaneous idle driver observations; no GPU work, CUDA contexts, training, lease changes, notifications or integrated bytes.",
        "rate_contract": "Installed NVML header describes KB/s from a20ms byte-counter interval. Exact driver window endpoints and training/P2P attribution unavailable; RX/TX calls are sequential.",
        "DRAM_byte_rates": None, "training_PCIe_byte_rates": None,
        "hardware_limit_proven": False}
    with args.output.open("x") as stream: json.dump(report, stream, indent=2); stream.write("\n")
    print(json.dumps({"report": str(args.output), "cards": len(rows),
        "return_codes": [[v["return_code"] for v in r["queries"].values()] for r in rows],
        "wall_seconds": report["wall_seconds"], "GPU_work": 0}))


if __name__ == "__main__": main()
