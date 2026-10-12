"""Default-off independent CPU strict readout; reuse retained full references."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2b_query_tiled_attention_readout_resume_20261008 as metrics


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(job, output):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Independent tile32 reader110s")))
    signal.setitimer(signal.ITIMER_REAL, 110)
    receipt = json.loads((job / "receipt.json").read_text())
    require(receipt["exit_code"] == 0 and not receipt["timed_out"] and not receipt.get("resource_violation"), "Completed bounded GPU operation required")
    worker = job / "worker"
    plan_path = worker / "executed-plan.json"
    plan = json.loads(plan_path.read_text())
    runtime = json.loads((worker / "tile32-local-operation.json").read_text())
    require(len(os.sched_getaffinity(0)) == 1 and plan.get("root_compile_operation_admission") is True
            and plan["dispatch_allowed"] is True and plan["default_off"] is False, "Root admitted operation / one CPU reader required")
    manifest = json.loads((job / "job.json").read_text())
    launch = json.loads((job / "launch.json").read_text())
    admitted_path = Path(manifest["command"][4])
    require(manifest["command"][:4] == [str(HERE.parents[2] / "benchmarks/.venv/bin/python"), str(HERE / "e2b-sm120-local-attention-tile32-resume-20261009-worker-v3.py"), "--run", "--plan"]
            and manifest["command"][5:] == ["--output", "{output}"]
            and json.loads(admitted_path.read_text()) == plan and sha(admitted_path) == runtime["plan_sha256"], "Actual root plan / operation argv differs")
    require(manifest["source_sha256"] == launch["source_sha256"] == {**plan["source_sha256"], str(admitted_path): sha(admitted_path)}
            and launch["job_sha256"] == sha(job / "job.json")
            and job.name == manifest["label"] == receipt["label"]
            and manifest["gpus"] == launch["gpus"] == receipt["gpus"] == [1]
            and launch["uuids"] == [plan["UUID"]] and launch["environment"]["CUDA_VISIBLE_DEVICES"] == plan["UUID"]
            and len(launch["cores"]) == manifest["cpu_threads"] == manifest["worker_threads"] == 1
            and manifest["max_ram_gib"] == 8 and manifest["timeout_seconds"] == 120
            and manifest["max_gpu_memory_mib"] == {"1": 4096}, "Actual pinned queue / resource envelope differs")
    for digest in set(manifest["source_sha256"].values()):
        require(sha(job / "sources" / digest) == digest, "Archived operation source changed")
    require(runtime["completed"] is True and runtime["schema"] == "e2b_sm120_local_tile32_operation_v1"
            and runtime["plan_sha256"] == sha(plan_path) and runtime["worker_sha256"] == plan["worker_sha256"]
            and runtime["kernel_sha256"] == plan["kernel_sha256"] and runtime["physical_GPU"] == 1
            and runtime["UUID"] == plan["UUID"] and runtime["capability"] == [12, 0]
            and runtime["CPU_affinity"] == launch["cores"] and runtime["precision_flags_all_false"] is True
            and runtime["worker_seconds"] <= 110 and runtime["peak_RSS_bytes"] <= 8 * 2**30
            and runtime["peak_reserved_bytes"] <= 3.5 * 2**30
            and runtime["final_GPU_used_MiB"] - runtime["baseline_GPU_used_MiB"] <= 4096,
            "Actual source/plan/GPU identity differs")
    for path, digest in plan["source_sha256"].items():
        require(sha(path) == digest, "Frozen operation or reader source changed: " + path)
    old_path = Path(plan["original_runtime"]["path"])
    require(sha(old_path) == plan["original_runtime"]["sha256"], "Original reference provenance changed")
    retained = json.loads(old_path.read_text())["cases"][:2]
    require(len(runtime["cases"]) == len(retained) == 2, "Complete two local cases required")
    cases = []
    for stage, old, case in zip(runtime["cases"], retained, plan["cases"]):
        name, tokens, dim, window = case
        require([stage["case"], stage["tokens"], stage["head_dim"], stage["window"]] == case
                and stage["original_represented_proof"] == old["proof"], "Represented case join differs")
        proof = Path(stage["proof"]["path"])
        require(proof == worker / (name + ".safetensors") and sha(proof) == stage["proof"]["sha256"], "Complete candidate output proof differs")
        data = metrics.arrays(proof, stage["tensors"])
        expected = {"input.Q": [1, 8, tokens, dim], "input.K": [1, 1, tokens, dim], "input.V": [1, 1, tokens, dim],
                    "input.gY": [1, tokens, 8, dim], "input.mask": [1, 1, tokens, tokens]}
        for arm in ("candidate", "candidate_repeat", "reference64"):
            expected.update({arm + ".Y": [1, tokens, 8, dim], arm + ".gQ": [1, 8, tokens, dim],
                             arm + ".gK": [1, 1, tokens, dim], arm + ".gV": [1, 1, tokens, dim]})
        require(set(data) == set(expected) and all(list(data[key].shape) == shape for key, shape in expected.items()), "Full Y/Q/shared-KV coverage differs")
        for key in expected:
            require(stage["tensors"][key]["dtype"] == ("F64" if key.startswith("reference64.") else "BF16"), "Actual retained/output precision differs")
            if key.startswith(("input.", "reference64.")):
                require(stage["tensors"][key]["payload_sha256"] == old["tensors"][key]["payload_sha256"], "Full represented input/incoming/reference bytes changed")
        require(set(stage["arm_call_ledgers"]) == {"candidate", "candidate_repeat"}, "Unexpected operation arm")
        for arm, calls in stage["arm_call_ledgers"].items():
            require(len(calls) == 1 and calls[0]["full_supplied_mask_verified"] is True
                    and calls[0]["finite_domain_verified"] is True and calls[0]["GQA_groups"] == 8
                    and calls[0]["forward_tile"] == [64, 32] and calls[0]["backward_tile"] == [32, 32], "Actual local contract witness missing")
        scores = {arm + "." + key: metrics.summarize(data["reference64." + key], data[arm + "." + key])
                  for arm in ("candidate", "candidate_repeat") for key in ("Y", "gQ", "gK", "gV")}
        import numpy as np
        cases.append({"case": name, "metrics": scores,
                      "repeat_unequal_bits_diagnostic": {key: int(np.count_nonzero(data["candidate." + key] != data["candidate_repeat." + key])) for key in ("Y", "gQ", "gK", "gV")},
                      "all_strict_gates_pass": all(row["coordinate_and_each_row_gates_pass"] for row in scores.values())})
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 2 * 2**30, "CPU reader2GiB cap exceeded")
    passed = all(row["all_strict_gates_pass"] for row in cases)
    result = {"schema": "e2b_sm120_tile32_local_independent_readout_v1", "status": "RETAINED_GENERATED_LOCAL_STRICT_PASS" if passed else "RETAINED_GENERATED_LOCAL_STRICT_FAILURE",
              "cases": cases, "all_required_local_strict_gates_pass": passed, "GPU_receipt": receipt,
              "reference_recomputed": False, "new_reference_GEMMs": 0,
              "repeatability_is_separate_from_accuracy": True, "actual7to8k_SFT_numerical_qualified": False,
              "training_quality_qualified": False, "broader_quality_qualified": False, "performance_qualified": False,
              "automatic_promotion": False, "wall_seconds": time.monotonic() - began,
              "peak_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({"status": result["status"], "output": str(output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--job", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0}')
        return
    require(args.job and args.output, "Retained closed job/fresh output required")
    run(args.job, args.output)


if __name__ == "__main__":
    main()
