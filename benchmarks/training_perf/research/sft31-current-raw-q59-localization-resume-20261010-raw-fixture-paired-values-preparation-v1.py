"""Default-off, single-pass BF16 boundary comparison; no contractions."""
import argparse
import hashlib
import heapq
import json
import math
import signal
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-raw-q59-localization-resume-20261010-"
PREP = HERE / (PREFIX + "raw-fixture-paired-values-preparation-v1.json")
QUALIFICATION = {k: False for k in ("numerical", "pilot", "broader_quality", "performance", "time_to_equivalent_quality", "hardware_limit")}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load(pin):
    data = Path(pin["path"]).read_bytes()
    require(len(data) <= 8 * 2**20 and hashlib.sha256(data).hexdigest() == pin["sha256"], "Pinned bounded prerequisite metadata")
    return json.loads(data)


class Reader:
    def __init__(self, pin, budget):
        self.pin, self.budget = pin, budget
        require(Path(pin["path"]).stat().st_size == pin["bytes"] == 498407888, "Fixed retained fixture size")
        self.stream = Path(pin["path"]).open("rb")
        self.digest = hashlib.sha256()
        self.offset = 0

    def read(self, count):
        require(0 <= count <= 4 * 2**20 and self.budget[0] + count <= 2**30, "Before-read1GiB logical budget")
        data = self.stream.read(count)
        require(len(data) == count, "Complete retained byte range")
        self.digest.update(data)
        self.offset += count
        self.budget[0] += count
        return data

    def header(self):
        size = int.from_bytes(self.read(8), "little")
        require(0 < size <= 2**20, "Bounded original safetensors header")
        entries = json.loads(self.read(size))
        entries.pop("__metadata__", None)
        return entries, self.offset

    def finish(self):
        require(self.offset == self.pin["bytes"] and self.digest.hexdigest() == self.pin["sha256"], "One-pass complete payload SHA and range closure")


def values(plan):
    prep = json.loads(PREP.read_text())
    require(plan["root_authorized"] is True and plan["default_off"] is False and all(plan[k] == v for k, v in prep.items() if k != "default_off"), "Root admitted exact protected value-comparison plan")
    native_gate, raw_gate, audit = (load(pin) for pin in (prep["native_gate"], plan["actual_raw_gate"], prep["native_self_audit"]))
    require(native_gate["status"] == "CLOSED_NATIVE_Q59_Q58_FIXTURE_ELIGIBLE" and raw_gate["status"] == "CLOSED_RAW_Q59_Q58_COUNTERPART_FIXTURE_ELIGIBLE_COMPARISON_HELD" and native_gate["actual_CUDA_fixture_eligible"] and raw_gate["actual_CUDA_fixture_eligible"] and all(native_gate["gates"].values()) and all(raw_gate["gates"].values()), "Actual source/lease/initial220/step1/cleanup/header prerequisite gates")
    native_meta = load(native_gate["metadata"])
    raw_meta = load(raw_gate["raw_metadata"])
    require(native_meta["step"] == raw_meta["step"] and native_meta["step"]["repetition"] == 1 and native_meta["step"]["batch_index"] == 0 and native_meta["step"]["global_target_tokens"] == 417 and native_meta["mode"] == "control" and raw_meta["mode"] == "candidate", "Original matching represented observation context")
    require(native_meta["completed"] and raw_meta["completed"] and native_meta["observers_restored"] and raw_meta["observers_restored"], "Actual completed producer and observer restoration")
    require(native_meta["payload"] == native_gate["payload"] and raw_meta["payload"] == raw_gate["payload"], "Exact earned payload joins")
    require(set(native_meta["records"]) == set(raw_meta["records"]) and len(raw_meta["records"]) == 4, "Both original chunks of two projections")
    expected = {}
    for record, original in native_meta["records"].items():
        raw = raw_meta["records"][record]
        require(all(original[k] == raw[k] for k in ("name", "part", "row_range", "spec")) and original["backward_completed"] and raw["backward_completed"], "Same source/spec/checkpoint/chunk")
        require(set(original["tensors"]) == set(raw["tensors"]), "Complete matching observed tensor names")
        for name, tensor in original["tensors"].items():
            other = raw["tensors"][name]
            require(tensor["dtype"] == other["dtype"] == "torch.bfloat16" and tensor["shape"] == other["shape"], "Same represented BF16 shape")
            expected[record + "|" + name] = (tensor, other, original["row_range"])
    require(len(expected) == 28, "Actual28 tensor pairs")
    # Numerical library imports occur only after root's closed prerequisite joins.
    import numpy as np
    budget = [0]
    left, right = Reader(native_meta["payload"], budget), Reader(raw_meta["payload"], budget)
    try:
        lh, lb = left.header()
        rh, rb = right.header()
        require(set(lh) == set(rh) == set(expected), "Actual captured header keys")
        ledger, summaries = [], {}
        position = 0
        for key in sorted(lh, key=lambda k: lh[k]["data_offsets"]):
            entry, other = lh[key], rh[key]
            native_tensor, raw_tensor, rows = expected[key]
            require(entry == other and entry["dtype"] == "BF16" and entry["shape"] == native_tensor["shape"] and entry["data_offsets"][0] == position, "Same contiguous represented tensor ranges")
            start, end = entry["data_offsets"]
            require(end - start == math.prod(entry["shape"]) * 2, "Exact BF16 represented byte range")
            width = entry["shape"][-1]
            total_rows = math.prod(entry["shape"][:-1])
            batch_rows = max(1, (2 * 2**20) // width)
            nd, rd = hashlib.sha256(), hashlib.sha256()
            unequal, unequal_rows, nnonzero, rnonzero = 0, 0, 0, 0
            nsq, rsq, dsq, maximum = 0.0, 0.0, 0.0, 0.0
            top, relative_rows, zero_rows = [], [], 0
            for first in range(0, total_rows, batch_rows):
                count = min(batch_rows, total_rows - first)
                nbytes = count * width * 2
                a_bytes, b_bytes = left.read(nbytes), right.read(nbytes)
                nd.update(a_bytes)
                rd.update(b_bytes)
                ai = np.frombuffer(a_bytes, dtype="<u2").reshape(count, width)
                bi = np.frombuffer(b_bytes, dtype="<u2").reshape(count, width)
                a = np.left_shift(ai.astype(np.uint32), 16).view(np.float32)
                b = np.left_shift(bi.astype(np.uint32), 16).view(np.float32)
                require(bool(np.isfinite(a).all()) and bool(np.isfinite(b).all()), "Independently finite represented boundaries: " + key)
                bits = ai != bi
                unequal += int(bits.sum())
                unequal_rows += int(bits.any(axis=1).sum())
                nnonzero += int(np.count_nonzero(a))
                rnonzero += int(np.count_nonzero(b))
                scale = np.maximum(np.abs(a).max(axis=1), np.abs(b).max(axis=1))
                divisor = np.where(scale > 0, scale, np.float32(1))
                an, bn = a / divisor[:, None], b / divisor[:, None]
                delta = bn - an
                na = np.sum(an * an, axis=1, dtype=np.float32)
                ra = np.sum(bn * bn, axis=1, dtype=np.float32)
                da = np.sum(delta * delta, axis=1, dtype=np.float32)
                ma = np.abs(delta).max(axis=1)
                row_unequal = bits.sum(axis=1)
                for row in range(count):
                    factor = float(scale[row]) ** 2
                    n2, r2, d2 = float(na[row]) * factor, float(ra[row]) * factor, float(da[row]) * factor
                    nsq += n2
                    rsq += r2
                    dsq += d2
                    maximum = max(maximum, float(ma[row]) * float(scale[row]))
                    relative = math.sqrt(d2 / n2) if n2 else None
                    if relative is None:
                        zero_rows += 1
                    else:
                        relative_rows.append(relative)
                    if row_unequal[row]:
                        info = {"row": first + row, "unequal_coordinates": int(row_unequal[row]), "relative_L2": relative, "difference_RMS": math.sqrt(d2 / width), "max_absolute": float(ma[row]) * float(scale[row]), "native_zero_context": n2 == 0}
                        score = (n2 == 0 and d2 > 0, relative or 0, info["difference_RMS"], first + row)
                        heapq.heappush(top, (score, info))
                        if len(top) > 10:
                            heapq.heappop(top)
            require(nd.hexdigest() == native_tensor["represented_sha256"] and rd.hexdigest() == raw_tensor["represented_sha256"], "One-pass per-tensor producer digest joins")
            elements = math.prod(entry["shape"])
            relative_rows.sort()
            quantile = lambda q: relative_rows[min(len(relative_rows) - 1, int(q * (len(relative_rows) - 1)))] if relative_rows else None
            summaries[key] = {"shape": entry["shape"], "source_chunk_rows": rows, "row_axis": "Flattened leading dimensions, final dimension is feature", "finite": True, "unequal_BF16_coordinates": unequal, "coordinate_count": elements, "rows_with_unequal_bits": unequal_rows, "native_nonzero": nnonzero, "raw_nonzero": rnonzero, "max_absolute": maximum, "native_RMS": math.sqrt(nsq / elements), "raw_RMS": math.sqrt(rsq / elements), "difference_RMS": math.sqrt(dsq / elements), "relative_L2": math.sqrt(dsq / nsq) if nsq else None, "native_zero_context": nsq == 0, "native_zero_rows": zero_rows, "row_relative_L2_p50": quantile(.5), "row_relative_L2_p95": quantile(.95), "row_relative_L2_max": quantile(1), "largest_differing_rows": [x[1] for x in sorted(top, reverse=True)]}
            ledger.append({"tensor": key, "native_file_range": [lb + start, lb + end], "raw_file_range": [rb + start, rb + end], "bytes_per_file": end - start, "each_range_read_once": True})
            position = end
        left.finish()
        right.finish()
        require(budget[0] == 996815776, "Exactly two complete retained files read once")
        return {"status": "CLOSED_PAIRED_BOUNDARY_VALUE_DIAGNOSTICS_COMPLETE_ALL_QUALIFICATION_HELD", "qualification": QUALIFICATION, "native_gate": prep["native_gate"], "raw_gate": plan["actual_raw_gate"], "native_self_audit": prep["native_self_audit"], "payloads": [native_meta["payload"], raw_meta["payload"]], "logical_payload_bytes": budget[0], "range_ledger": ledger, "metrics": summaries, "arithmetic_scope": "BF16 bits interpreted as FP32; scaled elementwise FP32 row statistics with Python scalar accumulation. No matrix contraction, reference, GPU or precision change.", "causality": prep["causality"], "first1024_scope": "q59 first1024 zero native gradient context is separate from tail201; relative_L2 is null when the native norm is zero."}
    finally:
        left.stream.close()
        right.stream.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"payload_reads":0,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan and args.output, "Root admitted value reader/output")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("120s paired value diagnostic deadline")))
    signal.alarm(120)
    began = time.monotonic()
    try:
        result = values(json.loads(args.plan.read_text()))
    except BaseException as error:
        result = {"status": "UNQUALIFIED_PAIRED_VALUE_DIAGNOSTIC_FAILURE", "primary": {"type": type(error).__name__, "message": str(error)}, "qualification": QUALIFICATION, "scope": "Provenance/finite/resource failure; no operation or quality-cause inference"}
    result["CPU_readout_seconds"] = time.monotonic() - began
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    signal.alarm(0)


if __name__ == "__main__":
    main()
