"""Create-only, CPU-only recipes for one four-update matched SFT screen."""
import hashlib
import importlib.util
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    directory = Path(__file__).resolve().parent
    root = directory.parents[2]
    spec = importlib.util.spec_from_file_location("pointer_recipe_queue", directory.parent / "gpu_queue.py")
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    draft = json.loads((directory / "pointer-av-integration-v1.sources.json").read_text())
    for name, digest in draft["draft_sources"].items():
        assert sha(root / name) == digest, name
    names = ["sft.py", "fused_softmax.py", "window_attention.py", "window_pointer_av.py",
             "window_softmax.py", "window_softmax.cu", "window_vjp.py", "window_vjp.cu",
             "softmax_backward.py", "softmax_backward.cu", "selective_checkpointing.py",
             "varying_input.py", "energy.py"]
    paths = [directory.parent / name for name in names]
    paths += [root / "benchmarks/gpu_setup/flops.py", root / "benchmarks/resum_training.py",
              root / "models/gemma-4-E2B-it/config.json",
              root / "benchmarks/results/training_perf/inputs/sft_e2b_8k_varying_v1.json",
              directory / "pointer-av-binaries-v2/e2b_pointer_av_research_v1.so",
              directory / "pointer_av.cu", directory / "pointer-av-integration-v1.analysis.json",
              directory / "pointer-av-integration-v1.checkpoint-verification.json"]
    sources = {str(path): sha(path) for path in paths}
    fixture_path = root / "benchmarks/results/training_perf/inputs/sft_e2b_8k_varying_v1.json"
    fixture = json.loads(fixture_path.read_text())
    batches = fixture["batches"][:4]
    tokens = sum(batch["global_input_tokens"] for batch in batches)
    targets = sum(batch["global_target_tokens"] for batch in batches)
    assert len(fixture["batches"]) == 6 and all(len(b["examples"]) == 6 for b in fixture["batches"])
    assert tokens == 183265 and targets == 2563
    products = []
    for role, softmax in [("control", "window_av_4090"), ("candidate", "window_pointer_av_4090")]:
        job = {"label": f"e2b_six_varying_pointer_av_{role}_v1_r4", "kind": "performance",
               "gpus": list(range(6)), "cpu_threads": 24, "worker_threads": 4,
               "max_ram_gib": 208, "timeout_seconds": 420,
               "max_gpu_memory_mib": {str(i): 30720 if i in [0, 1, 5] else 22528 for i in range(6)},
               "command": [str(root / "benchmarks/.venv/bin/torchrun"), "--standalone", "--nproc-per-node=6",
                           str(directory.parent / "sft.py"), "--model", "e2b", "--inputs", str(fixture_path),
                           "--output", "{output}", "--attention", "eager", "--softmax", softmax,
                           "--activation-storage", "gpu", "--assignment", "original", "--repeats", "4",
                           "--trajectory", "--checkpoint-cache", "mlp_window_capacity"],
               "environment": {"NCCL_P2P_LEVEL": "SYS", "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,GRAPH,P2P,SHM"},
               "decision": "One warmup then four changing-batch updates in continuous Adam state compare packed AV with frozen pointer-array AV. Early reject crashes, nonfinite values, incorrect batch/target coverage or no useful whole-loop speed gain. Record forward/backward, complete loop throughput, board energy and per-rank peak memory. Raw loss/gradient/state hashes diagnose implementation changes; they do not establish training quality. No automatic twelve-update continuation or repeated contraction FP64 test.",
               "source_sha256": sources, "diagnostic_timing": False,
               "measurement_scope": "Exclusive six-GPU four-update SFT integration screen; same 36-example fixture, first four six-example batches measured, GPU6 excluded; no held-out quality or convergence claim",
               "protocol": {"measured_updates": 4, "measured_batch_indices": [0, 1, 2, 3],
                            "global_input_tokens": tokens, "global_target_tokens": targets,
                            "warmup_batch_index": 0, "reset_state_between_measured_batches": False}}
        queue.validate(job)
        path = directory / f"pointer-av-integration-v1.{role}-manifest.json"
        with path.open("x") as stream:
            json.dump(job, stream, indent=2)
            stream.write("\n")
        products.append({"role": role, "path": str(path), "sha256": sha(path), "queue_source_verification": True})
    report = {"scope": "Ready source-pinned recipes, not dispatched by this script", "recipes": products,
              "applied_draft_sources_match": True, "thread_allocation": "24 aggregate CPU affinity, four per rank",
              "gpu_memory_cap_basis": "Same physical-card caps as completed six-GPU31B queue entry: 0/1/5 30GiB, 2/3/4 22GiB",
              "fixture_sha256": sha(fixture_path), "measured_input_tokens": tokens, "measured_target_tokens": targets,
              "source_sha256": {str(Path(__file__).resolve()): sha(Path(__file__).resolve()),
                                str(directory.parent / "gpu_queue.py"): sha(directory.parent / "gpu_queue.py")}}
    with (directory / "pointer-av-integration-v1.recipe-verification.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
