"""Default-off CPU localization of retained v3 gradients; never computes new references."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = "e2b-sm120-local-attention-tile32-resume-20261009-"
JOB = HERE.parents[2] / "benchmarks/results/training_perf/gpu_queue/jobs/e2b_sm120_local_tile32_compile_operation_resume_20261009_gpu1_v3"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def link(path):
    return {"path": str(path), "sha256": sha(path)}


def arrays(path, metadata):
    import numpy as np
    with path.open("rb") as stream:
        count = int.from_bytes(stream.read(8), "little")
        require(0 < count <= 8 * 2**20, "Bounded tensor header required")
        header = json.loads(stream.read(count))
    require(set(header) == set(metadata), "Exact retained tensor coverage required")
    end, result = 0, {}
    for key, entry in sorted(header.items(), key=lambda x: x[1]["data_offsets"][0]):
        m = metadata[key]
        begin, stop = entry["data_offsets"]
        width = 8 if entry["dtype"] == "F64" else 2
        require(entry["dtype"] in ("BF16", "F64") and entry["dtype"] == m["dtype"]
                and entry["shape"] == m["shape"] and begin == end
                and stop - begin == math.prod(entry["shape"]) * width, "Retained tensor extent differs")
        value = np.memmap(path, mode="r", dtype="<f8" if width == 8 else "<u2",
                          offset=8 + count + begin, shape=tuple(entry["shape"]))
        require(hashlib.sha256(memoryview(value)).hexdigest() == m["payload_sha256"], "Retained payload changed")
        result[key], end = value, stop
    require(8 + count + end == path.stat().st_size, "Hidden tensor file tail/gap")
    return result


def represented(bits):
    import numpy as np
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def canonical(value, key):
    # Always return (tokens, heads, features), preserving original leaf ordering.
    return value[0] if key == "Y" else value[0].transpose(1, 0, 2)


def norm_error(actual, reference):
    import numpy as np
    denominator = float(np.sum(reference * reference))
    numerator = float(np.sum((actual - reference)**2))
    return math.sqrt(numerator / denominator) if denominator else (0. if not numerator else None)


def intervals(mask):
    import numpy as np
    rows = np.flatnonzero(mask)
    result = []
    for n in rows.tolist():
        if result and n == result[-1][1] + 1:
            result[-1][1] = n
        else:
            result.append([n, n])
    return result


def output_patterns(data, key):
    import numpy as np
    a = canonical(represented(data["candidate." + key]), key)
    r = canonical(data["reference64." + key], key)
    repeat_bits = canonical(data["candidate_repeat." + key], key)
    candidate_bits = canonical(data["candidate." + key], key)
    require(a.shape == r.shape and np.isfinite(a).all() and np.isfinite(r).all(), "Full retained finite coverage differs")
    squared_error = np.sum((a - r)**2, axis=2)
    squared_reference = np.sum(r * r, axis=2)
    row_fail = squared_error > .0045**2 * squared_reference
    exact_zero = squared_reference == 0
    zero_fail = exact_zero & (squared_error != 0)
    row_ratio = np.divide(np.sqrt(squared_error), np.sqrt(squared_reference), out=np.zeros_like(squared_error), where=squared_reference != 0)
    by_residue = {}
    for period in (16, 32, 64):
        groups = []
        for residue in range(period):
            index = np.arange(residue, len(a), period)
            groups.append({"residue": residue, "rows_times_heads": int(row_fail[index].size),
                           "row_failures": int(row_fail[index].sum()),
                           "relative_L2": norm_error(a[index], r[index])})
        by_residue[str(period)] = groups
    blocks = []
    for begin in range(0, len(a), 32):
        stop = min(begin + 32, len(a))
        blocks.append({"begin": begin, "end_exclusive": stop, "row_failures": int(row_fail[begin:stop].sum()),
                       "relative_L2": norm_error(a[begin:stop], r[begin:stop])})
    probes = {}
    rows = np.arange(len(a))
    for bit in (1, 2, 4, 8, 16, 32, 64):
        mapped = rows ^ bit
        valid = mapped < len(a)
        probes["reference_row_xor_" + str(bit)] = norm_error(a[valid], r[mapped[valid]])
    features = np.arange(a.shape[2])
    for bit in (1, 2, 4, 8, 16, 32, 64, 128):
        probes["reference_feature_xor_" + str(bit)] = norm_error(a, r[..., features ^ bit])
    for bit in (1, 2, 4):
        if a.shape[1] == 8:
            probes["reference_head_xor_" + str(bit)] = norm_error(a, r[:, np.arange(8) ^ bit])
    coordinates = np.argwhere(zero_fail)
    repeat_coords = np.argwhere(candidate_bits != repeat_bits)
    zero_examples = [{"row": int(t), "head": int(h), "actual_max_abs": float(np.abs(a[t,h]).max()),
                      "actual_RMS": float(np.sqrt(np.mean(a[t,h]**2))),
                      "nonzero_features": int(np.count_nonzero(a[t,h]))} for t,h in coordinates[:16]]
    result = {"relative_L2": norm_error(a,r), "shape_tokens_heads_features": list(a.shape),
              "each_row_failures": int(row_fail.sum()), "exact_zero_reference_rows": int(exact_zero.sum()),
              "nonzero_actual_on_exact_zero_rows": int(zero_fail.sum()), "zero_row_examples": zero_examples,
              "failed_shared_row_intervals": intervals(row_fail[:,0]) if a.shape[1] == 1 else None,
              "actual_allzero_rows": int(np.count_nonzero(np.all(a == 0, axis=2))),
              "by_head": [{"head": h, "relative_L2": norm_error(a[:,h],r[:,h]),
                            "each_row_failures": int(row_fail[:,h].sum())} for h in range(a.shape[1])],
              "by_feature_block32": [{"begin": c, "end_exclusive": c+32,
                                     "relative_L2": norm_error(a[...,c:c+32],r[...,c:c+32])}for c in range(0,256,32)],
              "by_row_residue": by_residue, "by_row_block32": blocks,
              "simple_layout_permutation_probes": probes,
              "row_relative_error_quantiles": np.quantile(row_ratio, (.5,.95,.99,1)).tolist(),
              "repeat_bit_diagnostic": {"unequal_coordinates": int(len(repeat_coords)),
                                        "first16_tokens_head_feature": repeat_coords[:16].tolist(),
                                        "maximum_absolute_repeat_difference": float(np.abs(a-canonical(represented(data["candidate_repeat."+key]),key)).max()),
                                        "accuracy_gate_unchanged": True}}
    del a, squared_error, squared_reference, row_ratio
    return result


def run(output):
    began = time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Retained CPU localization110s")))
    signal.setitimer(signal.ITIMER_REAL, 108)
    require(len(os.sched_getaffinity(0)) == 1 and all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")), "One CPU/math thread required")
    receipt = json.loads((JOB/"receipt.json").read_text())
    runtime_path = JOB/"worker/tile32-local-operation.json"
    runtime = json.loads(runtime_path.read_text())
    qualified_readout = HERE/(PREFIX+"independent-readout-v3.json")
    qualification = json.loads(qualified_readout.read_text())
    require(receipt["exit_code"] == 0 and not receipt["timed_out"] and runtime["completed"] is True
            and qualification["status"] == "RETAINED_GENERATED_LOCAL_STRICT_FAILURE"
            and qualification["GPU_receipt"] == receipt, "Exact closed v3 qualification required")
    plan_path = JOB/"worker/executed-plan.json"
    require(sha(plan_path) == runtime["plan_sha256"], "Executed v3 source plan differs")
    plan = json.loads(plan_path.read_text())
    for path,digest in plan["source_sha256"].items():
        require(sha(path)==digest, "Pinned v3 source changed:"+path)
    cases = []
    for stage,verdict in zip(runtime["cases"],qualification["cases"]):
        require(stage["case"]==verdict["case"], "Actual case join differs")
        proof = Path(stage["proof"]["path"])
        require(sha(proof)==stage["proof"]["sha256"], "Actual full v3 proof changed")
        data = arrays(proof,stage["tensors"])
        patterns = {key:output_patterns(data,key)for key in ("Y","gQ","gK","gV")}
        for key,m in patterns.items():
            old = verdict["metrics"]["candidate."+key]
            require(abs(m["relative_L2"]-old["relative_L2"]) < 1e-12
                    and m["each_row_failures"]==old["each_row_failures"]
                    and m["nonzero_actual_on_exact_zero_rows"]==old["nonzero_error_on_exact_zero_rows"], "Existing strict metric join differs")
        cases.append({"case": stage["case"], "proof": stage["proof"], "patterns":patterns,
                      "original_incoming_shape": stage["tensors"]["input.gY"]["shape"],
                      "original_incoming_payload_SHA":stage["tensors"]["input.gY"]["payload_sha256"],
                      "qualification_unchanged":True})
        del data
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= 2*2**30,"2GiB CPU cap exceeded")
    require(not any(k=="torch" or k.startswith(("torch.","cutlass.","transformers."))for k in sys.modules),"Forbidden framework import")
    result = {"schema":"e2b_sm120_local_tile32_retained_backward_localization_v3",
              "status":"RETAINED_CPU_PATTERN_LOCALIZATION_COMPLETE_STRICT_FAILURE_UNCHANGED",
              "started_at_UTC":started,"finished_at_UTC":datetime.now(timezone.utc).isoformat(),
              "GPU_receipt":link(JOB/"receipt.json"),"runtime":link(runtime_path),
              "independent_strict_qualification":link(qualified_readout),"reader":link(Path(__file__)),
              "cases":cases,"diagnostic_scope":"Only full retained Y/gQ/shared-gK/shared-gV arrays and original represented incoming; pattern/permutation diagnostics do not change strict qualification",
              "new_reference_computations":0,"new_FP64_contractions":0,"framework_GPU_calls":0,
              "strict_policy_relaxed":False,"numerical_qualified":False,"training_quality_qualified":False,
              "performance_qualified":False,"automatic_promotion":False,
              "CPU_affinity":sorted(os.sched_getaffinity(0)),"wall_seconds":time.monotonic()-began,
              "peak_RSS_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    with output.open("x")as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({"status":result["status"],"output":str(output),"sha256":sha(output),"wall_seconds":result["wall_seconds"],"peak_RSS_bytes":result["peak_RSS_bytes"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","tensor_reads":0,"GPU_calls":0}')
        return
    require(args.output,"Fresh localization output required")
    run(args.output)


if __name__=="__main__":
    main()
