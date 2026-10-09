"""Default-off two-file diagnostics; earned identical native control is reused."""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import signal
import textwrap
import time

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-native-order-replicas-resume-20261010-"
PREP = HERE / (PREFIX + "replica-full-update-paired-reader-preparation-v1.json")
BASE = HERE / "sft31-current-raw-q59-localization-resume-20261010-raw-fixture-paired-values-preparation-v1.py"
QUALIFICATION = {k: False for k in ("numerical", "pilot", "broader_quality", "performance", "time_to_equivalent_quality", "hardware_limit")}
METADATA_BYTES = 0


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def metadata_load(pin):
    global METADATA_BYTES
    path = Path(pin["path"])
    size = path.stat().st_size
    require(size <= 8*2**20 and METADATA_BYTES+size <= 16*2**20, "Before-read bounded metadata ledger")
    METADATA_BYTES += size
    data = path.read_bytes()
    require(len(data) == size and hashlib.sha256(data).hexdigest() == pin["sha256"], "Exact prerequisite metadata pin")
    return json.loads(data)


def reuse():
    spec = importlib.util.spec_from_file_location("owned_original_BF16_statistics_reader", BASE)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    namespace = {**vars(original)}
    source = inspect.getsource(original.values)
    first = source.index('                ai = np.frombuffer(a_bytes, dtype="<u2")')
    last = source.index('            require(nd.hexdigest()', first)
    block = textwrap.dedent(source[first:last])
    state_names = ("unequal", "unequal_rows", "nnonzero", "rnonzero", "nsq", "rsq", "dsq", "maximum", "top", "relative_rows", "zero_rows")
    prefix = "def metric_block(np, a_bytes, b_bytes, width, count, first, state, key):\n"
    prefix += "    " + ", ".join(state_names) + " = (state[k] for k in " + repr(state_names) + ")\n"
    suffix = "    return {" + ", ".join(repr(k) + ": " + k for k in state_names) + "}\n"
    exec(compile(prefix + textwrap.indent(block, "    ") + suffix,
                 str(BASE) + ":unchanged_scaled_row_statistics", "exec"), namespace)
    return original, original.Reader, namespace["metric_block"], block


def gate_context(gates, metadata):
    required = {"source_and_leases", "common_initial220", "warmup_reset_update1_Adam",
                "strict_counts_flags_class_restoration", "observer_and_owner_cleanup",
                "checkpoint_identity", "header_completeness_and_producer_finite", "original_module_and_LoRA_contract"}
    candidate = gates[2]
    candidate_required = {"actual_source_AP_MF_archives", "controller_child_argv_and_all6_ancestor_leases",
        "common_initial220", "warmup_reset_genuine_update1_and_Adam1", "replica_region_counts_and_False5_returns",
        "registry_privateclass_observer_owner_cache_cleanup", "checkpoint_stat_and_header",
        "complete_headers_and_producer_finite_scope", "memory_time_artifact_caps"}
    require(candidate["status"] == "CLOSED_REPLICA32_RAW_Q59_Q58_UPDATE1_RUNTIME_ELIGIBLE_VALUES_PENDING"
            and candidate["closure_passed"] is True and candidate_required <= set(candidate["gates"]),
            "Actual root new replica closure, including registry cleanup")
    for index, gate in enumerate(gates):
        require(gate["actual_CUDA_fixture_eligible"] is True and (index == 2 or required <= set(gate["gates"])),
                "Original strict-control or actual new candidate prerequisite schema")
        require(all(gate["gates"].values()) and len(gate["per_rank"]) == 6,
                "Actual allsix provenance/state/lease/finite/cleanup gates before values")
    comparisons = []
    for rank in range(6):
        rows = [gate["per_rank"][rank] for gate in gates]
        require(all(row["rank"] == rank and row["Adamstep1_scalars"] == 220 for row in rows)
                and len({row["commoninitial220_sha256"] for row in rows}) == 1,
                "Same actual logical initial220/shard geometry and Adamstep1")
        require(all(math.isfinite(row["productive_gradient_norm"]) and row["productive_gradient_norm"] > 0
                    and len(row["productive_gradient_sha256"]) == 64 for row in rows), "Finite complete gradient witnesses")
        require(rows[0]["productive_gradient_sha256"] == rows[1]["productive_gradient_sha256"]
                and rows[0]["productive_gradient_norm"] == rows[1]["productive_gradient_norm"], "Earned strict controls still agree")
        require(rows[2]["strict_counts"] == {"warmup": 120, "productive": 120}
                and rows[2]["backward_calls"] == 120 and rows[2]["strict_scope_registry_nativeclass_restored"] is True,
                "Replica allsix original warmup/update1 strict-region contract")
        comparisons.append({"rank": rank, "initial220_equal": True, "Adamstep1_scalars": 220,
            "gradient_sha256_control_candidate": [rows[0]["productive_gradient_sha256"], rows[2]["productive_gradient_sha256"]],
            "gradient_hash_equal_diagnostic": rows[0]["productive_gradient_sha256"] == rows[2]["productive_gradient_sha256"],
            "global_norm_control_candidate": [rows[0]["productive_gradient_norm"], rows[2]["productive_gradient_norm"]]})
    for meta, gate in zip(metadata, gates):
        require(meta["completed"] and meta["observers_restored"] and meta["payload"] == gate["payload"]
                and meta["rank"] == 3 and len(meta["records"]) == 4, "Actual four completed/restored rank3 observations")
    require(metadata[0]["step"] == metadata[1]["step"] == metadata[2]["step"]
            and metadata[2]["step"]["repetition"] == 1 and metadata[2]["step"]["batch_index"] == 0
            and metadata[2]["step"]["global_target_tokens"] == 417,
            "Same reset/commoninitial/batch0/global417 target context")
    require([meta["mode"] for meta in metadata] == ["control", "candidate", "candidate"], "Native/raw-control/new raw-candidate ownership")
    return comparisons


def summarize(state, shape, row_range):
    n = math.prod(shape)
    relatives = sorted(state["relative_rows"])
    quantile = lambda q: relatives[min(len(relatives)-1, int(q*(len(relatives)-1)))] if relatives else None
    return {"shape": shape, "source_chunk_rows": row_range, "finite": True,
        "unequal_BF16_coordinates": state["unequal"], "rows_with_unequal_bits": state["unequal_rows"],
        "coordinate_count": n, "control_nonzero": state["nnonzero"], "candidate_nonzero": state["rnonzero"],
        "max_absolute": state["maximum"], "control_RMS": math.sqrt(state["nsq"]/n),
        "candidate_RMS": math.sqrt(state["rsq"]/n), "difference_RMS": math.sqrt(state["dsq"]/n),
        "relative_L2": math.sqrt(state["dsq"]/state["nsq"]) if state["nsq"] else None,
        "control_zero_context": state["nsq"] == 0, "control_zero_rows": state["zero_rows"],
        "row_relative_L2_p50": quantile(.5), "row_relative_L2_p95": quantile(.95), "row_relative_L2_max": quantile(1),
        "largest_differing_rows": [x[1] for x in sorted(state["top"], reverse=True)]}


def values(plan):
    prep = json.loads(PREP.read_text())
    require(set(plan) == set(prep) | {"root_authorized"} and plan["root_authorized"] is True
            and plan["default_off"] is False and isinstance(plan["actual_candidate_gate"], dict)
            and all(plan[k] == v for k, v in prep.items() if k != "default_off"),
            "Root exact protected two-file plan plus actual closed candidate gate")
    require(hashlib.sha256(BASE.read_bytes()).hexdigest() == prep["retained_reader"]["sha256"], "Exact original statistical source")
    require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == prep["reader_source"]["sha256"], "Exact frozen successor reader")
    original, Reader, block, _ = reuse()
    retained = metadata_load(prep["retained_paired_values"])
    require(len(retained["metrics"]) == 28 and all(x["finite"] and x["unequal_BF16_coordinates"] == 0 for x in retained["metrics"].values()),
            "Reuse earned strict4 control28 value correspondence; no reference replay")
    pins = [prep["strict_native_gate"], prep["strict_raw_gate"], plan["actual_candidate_gate"]]
    gates = [metadata_load(pin) for pin in pins]
    metadata = [metadata_load(gate["metadata"]) for gate in gates]
    state_comparisons = gate_context(gates, metadata)
    require([gate["payload"] for gate in gates[:2]] == retained["payloads"], "Exact retained strict-control files")
    require(retained["payloads"][0]["sha256"] == retained["payloads"][1]["sha256"],
            "Earned whole native/raw control bytes identical; no duplicate control read")
    expected = {}
    for record, native in metadata[0]["records"].items():
        records = [meta["records"][record] for meta in metadata]
        require(all(all(x[k] == native[k] for k in ("name", "part", "row_range", "spec"))
                    and x["backward_completed"] and set(x["tensors"]) == set(native["tensors"]) for x in records),
                "Same original projection/chunk/spec and complete represented tensors")
        for name in native["tensors"]:
            tensors = [x["tensors"][name] for x in records]
            require(all(x["dtype"] == "torch.bfloat16" and x["shape"] == tensors[0]["shape"] for x in tensors), "Same BF16 geometry")
            require(tensors[0]["represented_sha256"] == tensors[1]["represented_sha256"], "Earned native/raw represented control witnesses")
            expected[record + "|" + name] = (tensors, native["row_range"])
    require(len(expected) == 28, "Exactly28 full/tail boundary witnesses")
    import numpy as np
    budget, metrics, ledger = [0], {}, []
    with ExitStack() as stack:
        streams = []
        for gate in gates[1:]:
            reader = Reader(gate["payload"], budget)
            stack.callback(reader.stream.close)
            streams.append(reader)
        headers = [reader.header() for reader in streams]
        require(all(set(header) == set(expected) for header, _ in headers), "Exact control/candidate header keysets")
        position = 0
        for key in sorted(headers[0][0], key=lambda k: headers[0][0][k]["data_offsets"]):
            entries = [header[key] for header, _ in headers]
            entry = entries[0]
            tensors, row_range = expected[key]
            require(all(x == entry for x in entries) and entry["dtype"] == "BF16" and entry["shape"] == tensors[0]["shape"]
                    and entry["data_offsets"][0] == position, "Same contiguous control/candidate represented ranges")
            start, end = entry["data_offsets"]
            require(end-start == math.prod(entry["shape"])*2, "Exact BF16 range bytes")
            width, rows = entry["shape"][-1], math.prod(entry["shape"][:-1])
            batch_rows = max(1, (2*2**20)//width)
            state = {k: 0 for k in ("unequal", "unequal_rows", "nnonzero", "rnonzero", "nsq", "rsq", "dsq", "maximum", "zero_rows")}
            state.update(top=[], relative_rows=[])
            digests = [hashlib.sha256() for _ in range(2)]
            for first in range(0, rows, batch_rows):
                count = min(batch_rows, rows-first)
                chunks = [reader.read(count*width*2) for reader in streams]
                for digest, chunk in zip(digests, chunks):
                    digest.update(chunk)
                state = block(np, chunks[0], chunks[1], width, count, first, state, key)
            require(all(digest.hexdigest() == tensor["represented_sha256"] for digest, tensor in zip(digests, tensors[1:])), "Two one-pass represented tensor digests")
            metrics[key] = summarize(state, entry["shape"], row_range)
            ledger.append({"tensor": key, "file_ranges": [[base+start, base+end] for _, base in headers],
                           "bytes_per_file": end-start, "each_range_read_once": True})
            position = end
        for reader in streams:
            reader.finish()
    require(budget[0] == 996815776, "Exactly two complete498407888B files, single pass")
    return {"status": "CLOSED_REPLICA_UPDATE1_BOUNDARY_DIAGNOSTICS_ALL_QUALIFICATION_HELD", "qualification": QUALIFICATION,
        "gates": pins, "payloads": [gate["payload"] for gate in gates], "state_diagnostics": state_comparisons,
        "metrics": metrics, "range_ledger": ledger, "logical_payload_bytes": budget[0],
        "prerequisite_metadata_read_bytes": METADATA_BYTES,
        "native_control_reuse": prep["retained_paired_values"], "streamed_payloads": [gate["payload"] for gate in gates[1:]],
        "scope": "Complete original update1 provenance plus28 BF16 boundaries against raw strict4; native strict4 represented bytes are identical under reused prior one-pass evidence. Scaled FP32 elementwise row statistics; no contraction/reference/replay.",
        "limits": "Cross-job semantic diagnostic, no performancecomparison or absolute/pilot accuracy. Zero-gradient first1024 context remains separate from tail201. Reduced differences do not locate independent local failures on allranks."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"payload_reads":0,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan and args.output, "Root paired-reader plan/output")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("120s two-file diagnostic deadline")))
    signal.alarm(120)
    started = time.monotonic()
    failed = False
    try:
        result = values(json.loads(args.plan.read_text()))
    except BaseException as error:
        failed = True
        result = {"status": "UNQUALIFIED_REPLICA_UPDATE1_DIAGNOSTIC_FAILURE", "qualification": QUALIFICATION,
                  "primary": {"type": type(error).__name__, "message": str(error)}}
    result["CPU_readout_seconds"] = time.monotonic()-started
    body = json.dumps(result, indent=2, allow_nan=False) + "\n"
    require(len(body.encode()) <= 2**20, "Bounded1MiB scalar result")
    args.output.write_text(body)
    signal.alarm(0)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
