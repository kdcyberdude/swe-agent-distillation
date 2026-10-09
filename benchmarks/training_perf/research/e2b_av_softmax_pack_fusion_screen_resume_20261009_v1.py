"""Root-admitted retained-input screen; never a training/full-job benchmark."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import sys
import time
from types import SimpleNamespace


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prespec", type=Path, required=True)
    parser.add_argument("--admitted-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.prespec.read_text())
    admission = json.loads(args.admitted_plan.read_text())
    if (admission.get("worker_sha256") != sha(__file__)
            or admission.get("prespec_sha256") != sha(args.prespec)
            or admission.get("gpu_uuid") != spec["gpu_uuid"]
            or admission.get("one_shot") is not True):
        raise RuntimeError("Missing matching root admission")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != spec["gpu_uuid"]:
        raise RuntimeError("Expose exactly the admitted GPU UUID")
    for path, expected in spec["source_sha256"].items():
        if sha(path) != expected:
            raise RuntimeError(f"Source changed: {path}")
    # Large payload hashes are checked once by root admission; no duplicate I/O.
    if admission.get("retained_payload_sha256") != spec["retained_payload_sha256"]:
        raise RuntimeError("Admission must bind the retained input and reference hashes")
    for path, expected in spec["retained_payload_stat"].items():
        stat = Path(path).stat()
        if [stat.st_size, stat.st_mtime_ns] != expected:
            raise RuntimeError(f"Retained payload changed: {path}")
    if args.output.exists():
        raise RuntimeError("Retain a unique result directory")
    args.output.mkdir(parents=True)
    result = {"status": "preflight", "started_utc": datetime.now(timezone.utc).isoformat(),
              "scope": spec["scope"], "prespec_sha256": sha(args.prespec),
              "admitted_plan_sha256": sha(args.admitted_plan),
              "qualification": {"numerical": False, "pilot_training": False,
                                "broader_quality": False, "whole_job_performance": False}}
    destination = args.output / "result.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    try:
        import torch
        from safetensors.torch import load_file
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from window_attention import packed, attention_window_av_4090
        from window_softmax import extension as baseline_extension
        from window_vjp import extension as backward_extension
        from e2b_av_softmax_pack_fusion_resume_20261009_v1 import (
            extension as candidate_extension, attention_fused_softmax_pack_av_4090)
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 9):
            raise RuntimeError("This screen requires exactly one SM89 GPU")
        properties = torch.cuda.get_device_properties(0)
        if "GPU-" + str(properties.uuid).removeprefix("GPU-") != spec["gpu_uuid"]:
            raise RuntimeError("CUDA UUID differs from root allocation")
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.cuda.set_per_process_memory_fraction(spec["gpu_memory_limit_bytes"] / properties.total_memory)
        result.update(torch=torch.__version__, gpu={"name": properties.name, "uuid": str(properties.uuid)},
                      driver=Path("/proc/driver/nvidia/version").read_text())
        cpu = load_file(spec["fixture_path"])
        reference = load_file(spec["reference_path"])
        meta = json.loads(Path(spec["metadata_path"]).read_text())
        tokens = cpu["query"].shape[-2]
        if tokens != 7593 or any(t.dtype != torch.bfloat16 for t in cpu.values()):
            raise RuntimeError("Unexpected represented fixture")
        values = {}
        for name in ("query", "key", "value"):
            tensor = torch.empty_strided(cpu[name].shape, meta["strides"][name], device="cuda", dtype=torch.bfloat16)
            tensor.copy_(cpu[name]).requires_grad_(True)
            values[name] = tensor
        mask, upstream = [cpu[name].to("cuda") for name in ("mask", "upstream_gradient")]
        module = SimpleNamespace(num_key_value_groups=8, training=True, is_sliding=True, sliding_window=512)
        with torch.no_grad():
            scores, unused_values, packed_mask, _ = packed(**values, attention_mask=mask, width=577)
            scores, packed_mask = scores.contiguous(), packed_mask.contiguous()
            del unused_values
        # Bound compilation separately; the queue also bounds the process tree.
        def deadline(signum, frame):
            raise TimeoutError("Declared compile/screen phase deadline reached")

        signal.signal(signal.SIGALRM, deadline)
        signal.setitimer(signal.ITIMER_REAL, 150)
        compile_began = time.perf_counter()
        candidate = candidate_extension()
        baseline = baseline_extension()
        backward_extension()
        signal.setitimer(signal.ITIMER_REAL, 0)
        result["compile_wall_seconds"] = time.perf_counter() - compile_began

        def base_operation():
            p32, unused_half = baseline.forward(scores, packed_mask, tokens)
            probability, halo_values = baseline.pack_av(p32, values["value"], tokens)
            return p32, probability, halo_values

        def new_operation():
            return candidate.forward_av(scores, packed_mask, values["value"], tokens)

        def exact(label, observed, expected):
            checks = {}
            for name, tensor in observed.items():
                other = expected[name]
                checks[name] = {"finite": bool(torch.isfinite(tensor).all()),
                                "bytes_exact": bool(torch.equal(tensor.contiguous().view(torch.uint8),
                                                                 other.contiguous().view(torch.uint8)))}
            result.setdefault("correctness", {})[label] = checks
            if not all(c["finite"] and c["bytes_exact"] for c in checks.values()):
                raise RuntimeError(f"First numerical failure: {label}; do not time/promote")

        names = ("packed_probability32", "halo_probability16", "halo_values16")
        control, fused = base_operation(), new_operation()
        exact("suboperation_vs_current", dict(zip(names, fused)), dict(zip(names, control)))
        del control, fused

        def component(function, retain=False):
            for tensor in values.values():
                tensor.grad = None
            output = function(module, **values, attention_mask=mask, scaling=1., dropout=0., softcap=None)[0]
            output.backward(upstream)
            if retain:
                return {"output": output.detach().cpu().contiguous(),
                        **{name: tensor.grad.detach().cpu().contiguous() for name, tensor in values.items()}}

        exact("current_component_vs_retained_isolated_native", component(attention_window_av_4090, True), reference)
        exact("fused_component_vs_retained_isolated_native", component(attention_fused_softmax_pack_av_4090, True), reference)
        result["qualification"]["numerical"] = True
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        signal.setitimer(signal.ITIMER_REAL, 60)

        def timed(function, iterations):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            wall = time.perf_counter()
            start.record()
            for _ in range(iterations):
                function()
            end.record()
            end.synchronize()
            return {"cuda_stream_ms_per_iteration": start.elapsed_time(end) / iterations,
                    "wall_seconds_per_iteration": (time.perf_counter() - wall) / iterations}

        def compare(label, control, fused, pairs, iterations):
            for _ in range(2):
                control()
                fused()
            torch.cuda.synchronize()
            rows = []
            for pair in range(pairs):
                if time.perf_counter() - began > 60:
                    raise RuntimeError("Warmed component screen exceeded 60 seconds")
                order = (("control", control), ("candidate", fused)) if pair % 2 == 0 else (("candidate", fused), ("control", control))
                row = {"pair": pair, "order": [name for name, _ in order]}
                for name, function in order:
                    row[name] = timed(function, iterations)
                row["candidate_over_control"] = row["candidate"]["cuda_stream_ms_per_iteration"] / row["control"]["cuda_stream_ms_per_iteration"]
                rows.append(row)
                result.setdefault("measurements", {})[label] = rows
                if len(rows) >= 2 and all(x["candidate_over_control"] >= 1.10 for x in rows[-2:]):
                    result["early_stop"] = f"{label}: two consecutive pairs at least 10% slower"
                    break
            return statistics.median(x["candidate_over_control"] for x in rows)

        ratio = compare("softmax_and_av_pack_only", base_operation, new_operation, 8, 4)
        result["suboperation_median_candidate_over_control"] = ratio
        if ratio <= 0.99:
            ratio = compare("isolated_attention_forward_and_vjp",
                            lambda: component(attention_window_av_4090),
                            lambda: component(attention_fused_softmax_pack_av_4090), 4, 2)
            result["component_median_candidate_over_control"] = ratio
        result.update(status="screen_closed", warmed_screen_wall_seconds=time.perf_counter() - began,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as error:
        result.update(status="failed", first_error=f"{type(error).__name__}: {error}")
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        destination.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({key: result.get(key) for key in ("status", "first_error", "qualification", "early_stop")}), flush=True)


if __name__ == "__main__":
    main()
