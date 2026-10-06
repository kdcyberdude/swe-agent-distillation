"""Measure native saved-input storage lifetime on the nested CPU fixture."""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
from torch.multiprocessing.reductions import StorageWeakRef

import qat_checkpoint_storage_cpu_v1 as observer
import qat_chunked_activations_policy_v1 as chunks
import qat_recomputed_mlp_policy_v1 as mlp
import qat_recomputed_qv_norm_policy_v1 as nested

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "grpo_workstation_lab/experiments/RECOMPUTEDCHECKPOINTLIFETIMECPU1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def live_storages(selected):
    alive = [row for row in selected.values() if not row["storage_reference"].expired()]
    return {"storages": len(alive), "bytes": sum(row["bytes"] for row in alive)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert manifest["id"] == "RECOMPUTEDCHECKPOINTLIFETIMECPU1"
    assert manifest["resource_request"]["physical_gpu_indices"] == []
    assert Path(manifest["resource_request"]["artifact_root"]) == OUT
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["QAT_LAB_GPU_LEASE"] == "0"
    assert os.environ.get("INVOCATION_ID") and not torch.cuda.is_initialized()
    pins = manifest["source_sha256"]
    assert all(sha(ROOT / name) == digest for name, digest in pins.items())
    started = time.monotonic()

    # StorageWeakRef must track shared storage after the original tensor dies.
    tensor = torch.ones(2)
    alias = tensor.detach()
    reference = StorageWeakRef(tensor.untyped_storage())
    del tensor
    assert not reference.expired()
    del alias
    assert reference.expired()

    original_factory, original_backward = chunks.make_chunked_activations_policy, torch.Tensor.backward
    cases = []
    topology = []

    def construct(base):
        policy = nested.make_recomputed_qv_norm_policy(base)
        layers = policy.text_model.layers
        counts = {
            "q": sum(type(l.self_attn.q_proj) is nested.RecomputedLoRA for l in layers),
            "v": sum(type(l.self_attn.v_proj) is nested.RecomputedLoRA for l in layers),
            "q_norm": sum(type(l.self_attn.q_norm) is nested.RecomputedQNorm for l in layers),
            "mlp": sum(type(l.mlp) is mlp.RecomputedMLP for l in layers),
        }
        assert counts == {"q": 60, "v": 60, "q_norm": 60, "mlp": 60}
        assert all(p.is_meta for p in policy.parameters())
        topology.append(counts)
        return policy

    def measured_backward(loss, *positional, **keywords):
        frame = sys._getframe(1)
        assert frame.f_code is observer.audit.__code__
        local = frame.f_locals
        source_ids = {row["storage"] for row in local["forward_inputs"]}
        selected = {}
        for row in local["packed"]:
            payload = row["reference"]()
            if row["source_storage"] in source_ids and payload is not None:
                selected.setdefault(row["payload_storage"], {
                    "bytes": row["storage_bytes"],
                    "storage_reference": StorageWeakRef(payload.untyped_storage()),
                })
            del payload
        assert len(selected) == 60
        before = live_storages(selected)
        assert before == {"storages": 60, "bytes": 60 * local["length"] * 16 * 2}
        result = original_backward(loss, *positional, **keywords)
        immediate = live_storages(selected)
        caller_graph_held = local["loss"].grad_fn is not None
        collected = gc.collect()
        after_gc = live_storages(selected)
        cases.append({"length": local["length"], "storage_context_label": local["mode"],
            "actual_device": "cpu", "before_backward": before,
            "after_backward_with_caller_loss_held": immediate,
            "after_gc_with_caller_loss_held": after_gc, "gc_objects_collected": collected,
            "caller_loss_graph_still_held": caller_graph_held, "references": selected})
        del local, frame
        return result

    with patch.object(chunks, "make_chunked_activations_policy", construct), \
            patch.object(torch.Tensor, "backward", measured_backward):
        raw = observer.audit()
    assert chunks.make_chunked_activations_policy is original_factory
    assert torch.Tensor.backward is original_backward
    assert len(topology) == 1 and len(cases) == 4
    for row in cases:
        row["after_observer_return"] = live_storages(row["references"])
    gc.collect()
    for row in cases:
        row["after_observer_return_and_gc"] = live_storages(row.pop("references"))
    assert all(sha(ROOT / name) == digest for name, digest in pins.items())
    assert not torch.cuda.is_initialized()
    proc = Path(f"/proc/{os.getpid()}")
    result = {
        "schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "cpu_native_storage_lifetime_observed_full_model_unqualified",
        "pid": os.getpid(), "start_ticks": int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19]),
        "invocation_id": os.environ["INVOCATION_ID"], "cgroup": (proc / "cgroup").read_text().strip(),
        "manifest_sha256": sha(args.manifest), "source_sha256": pins,
        "storage_alias_control": {"alive_with_detached_alias": True, "expired_after_alias_deletion": True},
        "factory": "qat_recomputed_qv_norm_policy_v1", "synthetic_nested_module_counts": topology[0],
        "lifetime_cases": cases, "original_observer_output_under_nested_factory": raw,
        "elapsed_seconds": time.monotonic() - started, "cuda_initialized": False,
        "optimizer_steps": 0, "real_checkpoint_values_loaded": False,
        "limitations": [
            "Synthetic 60-layer BF16 CPU geometry H16, head dimensions4/8, V40 and60 v projections; real model H5376 and50 v projections are not exercised.",
            "Installed save_on_cpu is exercised on CPU tensors, without real D2H, CUDA allocator/FSDP or asynchronous transfer lifetimes.",
            "StorageWeakRef tracks underlying StorageImpl ownership across tensor aliases; expiration is not an OS RSS or allocator-cache measurement.",
            "Observer contexts labeled gpu are default saved-tensor hooks on CPU, not a GPU run.",
            "The gc samples explicitly force collection; immediate post-backward samples precede that intervention.",
            "This is per-segment lifetime evidence, not concurrent six-rank scheduling, genuine verifier reward, update/resume or target-length qualification.",
        ],
    }
    with (OUT / "result.json").open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps({"status": result["status"], "lifetime_cases": cases,
                      "elapsed_seconds": result["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
