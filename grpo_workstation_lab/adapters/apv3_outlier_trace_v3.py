"""No-update six-rank trace of frozen #5 FIRST outlier prefixes and full input.

GPU execution requires a parent-issued exclusive six-card lease and independent
review. This adapter never serves a model, executes Docker, or trains weights.
"""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import math
import os
import signal
from pathlib import Path
import sys
import time
import traceback

import replay_v3_first as replay
from qat_train import BASE, ROOT, init_qat_fsdp2_policy

LAB = ROOT / "grpo_workstation_lab"
MANIFEST = LAB / "experiments/APV3OUTLIERTRACE2/manifest.json"
INDICES = (88, 103, 147, 156)
PREFIX_LENGTHS = (1391, 1406, 1450, 1459)
FULL_LENGTH = 1485
RAWMAP = LAB / "experiments/APV3RAWMAP0/result.json"
RAWMAP_SHA = "be075f7724797cbbb7bca5bc42093e26214f541213445d825228b395437c21fe"
SOURCE_NAMES = {
    "grpo_workstation_lab/adapters/apv3_outlier_trace_v3.py",
    "grpo_workstation_lab/orchestration/apv3_outlier_trace2_monitor.py",
    "grpo_workstation_lab/orchestration/stack_monitor.py",
    "grpo_workstation_lab/orchestration/sample_resource.py",
    "grpo_workstation_lab/orchestration/lease_run.py",
    "grpo_workstation_lab/adapters/replay_v3_first.py",
    "grpo_workstation_lab/adapters/qat_train.py",
    "grpo_workstation_lab/adapters/qat_full_update.py",
    "grpo_workstation_lab/adapters/qat_load_probe.py",
    "benchmarks/resum_training.py",
    "benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py",
    "benchmarks/.venv/lib/python3.12/site-packages/transformers/masking_utils.py",
    "benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py",
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(path: Path) -> str:
    return replay.file_sha(path)


def plan(prompt_count: int, action_count: int, indices=INDICES) -> list[dict]:
    require(prompt_count == 1302 and action_count == 183 and
            tuple(indices) == INDICES, "frozen #5 FIRST index plan differs")
    return [{"action_index": j, "target_position": prompt_count + j,
             "query_position": prompt_count + j - 1,
             "prefix_input_length": prompt_count + j + 1}
            for j in indices]


def validate_manifest() -> dict:
    row = json.loads(MANIFEST.read_text())
    pins = row.get("code_sha256") or {}
    require(row.get("id") == "APV3OUTLIERTRACE2" and
            row.get("input_manifest_sha256") == replay.INPUT_SHA and
            row.get("action_capture_sha256") == replay.ACTION_SHA and
            row.get("rawmap_result_sha256") == RAWMAP_SHA and
            row.get("base_sha256") == replay.BASE_SHA and
            row.get("action_indices") == list(INDICES) and
            row.get("prefix_input_lengths") == list(PREFIX_LENGTHS) and
            row.get("full_input_length") == FULL_LENGTH and
            row.get("optimizer_step") is False and
            row.get("qualified_for_optimizer") is False and
            row.get("resource_request", {}).get("timeout_seconds") == 1800 and
            set(pins) == SOURCE_NAMES,
            "outlier trace proposal manifest differs")
    for name, expected in pins.items():
        require(sha(ROOT / name) == expected,
                f"outlier trace source changed: {name}")
    return row


def mask_row(mask, query_position: int, sequence_length: int,
             layer_type: str, torch, *, is_causal: bool) -> dict:
    """Summarize the exact mask object passed to a Gemma4 attention layer."""
    if mask is None:
        require(layer_type == "full_attention" and is_causal is True,
                "implicit mask requires observed causal full-attention module")
        vector = bytes(1 if k <= query_position else 0 for k in range(sequence_length))
        return {"representation": "implicit_sdpa_causal", "query_position": query_position,
                "key_count": sequence_length, "allowed_count": query_position + 1,
                "allowed_first": 0, "allowed_last": query_position,
                "future_allowed_count": 0, "actual_module_is_causal": is_causal,
                "row_sha256": hashlib.sha256(vector).hexdigest(),
                "row_sha256_kind": "inferred_from_observed_is_causal_not_tensor"}
    require(mask.ndim == 4 and mask.shape[0] == 1 and
            mask.shape[-2] > query_position and mask.shape[-1] >= sequence_length,
            "actual attention mask shape differs")
    row = mask[0, 0, query_position, :sequence_length]
    allowed = row if row.dtype == torch.bool else row == 0
    vector = allowed.to(dtype=torch.uint8, device="cpu").tolist()
    enabled = [i for i, flag in enumerate(vector) if flag]
    require(enabled and enabled[-1] <= query_position,
            "actual attention mask leaks future keys or has no keys")
    return {"representation": "explicit_" + str(row.dtype),
            "actual_module_is_causal": is_causal,
            "query_position": query_position, "key_count": len(vector),
            "allowed_count": len(enabled), "allowed_first": enabled[0],
            "allowed_last": enabled[-1],
            "future_allowed_count": sum(vector[query_position + 1:]),
            "row_sha256": hashlib.sha256(bytes(vector)).hexdigest(),
            "row_sha256_kind": "observed_tensor_row"}


def head_stage(hidden, head, token_id: int, query_position: int, torch) -> dict:
    """One selected Gemma4 head score with its numerator/normalizer stages."""
    logits = head(hidden[query_position:query_position + 1]).float().squeeze(0)
    require(logits.ndim == 1 and 0 <= token_id < logits.numel(),
            "selected head target or vocabulary differs")
    capped = torch.tanh(logits / 30.0) * 30.0
    before = float(logits[token_id].item())
    after = float(capped[token_id].item())
    normalizer = float(torch.logsumexp(capped, dim=-1).item())
    score = float(torch.log_softmax(capped, dim=-1)[token_id].item())
    require(all(math.isfinite(x) for x in (before, after, normalizer, score)) and
            abs(score - (after - normalizer)) <= 2e-5,
            "selected softcapped head score is nonfinite or inconsistent")
    return {"selected_pre_softcap_logit": before,
            "selected_post_softcap_logit": after,
            "full_vocab_post_softcap_logsumexp": normalizer,
            "selected_raw_logprob": score}


def trace_forward(policy, ids, selected: list[dict], torch) -> dict[int, dict]:
    """Capture masks actually received by first sliding/full attention layers."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    length = int(ids.numel())
    wanted = {row["action_index"]: row for row in selected
              if row["prefix_input_length"] <= length}
    masks: dict[str, dict[int, dict]] = {}
    handles = []
    for layer_index, layer_type in ((0, "sliding_attention"), (5, "full_attention")):
        require(policy.config.layer_types[layer_index] == layer_type,
                "Gemma4 layer type differs")
        def capture(_module, _args, kwargs, *, kind=layer_type):
            require(kind not in masks, "attention hook called twice")
            actual = kwargs.get("attention_mask")
            causal = getattr(_module, "is_causal", None)
            require(type(causal) is bool, "actual attention is_causal flag unavailable")
            masks[kind] = {j: mask_row(actual, row["query_position"], length,
                                       kind, torch, is_causal=causal) for j, row in wanted.items()}
        handles.append(policy.text_model.layers[layer_index].self_attn.register_forward_pre_hook(
            capture, with_kwargs=True))
    try:
        with torch.no_grad(), sdpa_kernel(backends=[SDPBackend.MATH]):
            hidden = policy(ids.unsqueeze(0)).squeeze(0)
            require(set(masks) == {"sliding_attention", "full_attention"},
                    "actual attention masks were not observed")
            result = {}
            for j, row in wanted.items():
                result[j] = {"input_length": length,
                             "input_ids_sha256": hashlib.sha256(json.dumps(
                                 ids.tolist(), separators=(",", ":")).encode()).hexdigest(),
                             "absolute_target_position": row["target_position"],
                             "query_position": row["query_position"],
                             "target_token_id": int(ids[row["target_position"]].item()),
                             "mask_rows": {kind: masks[kind][j] for kind in masks},
                             **head_stage(hidden, policy.lm_head,
                                          int(ids[row["target_position"]].item()),
                                          row["query_position"], torch)}
            return result
    finally:
        for handle in handles:
            handle.remove()


def zero_swap_gate(dist, rank: int, phase: str) -> None:
    """Coordinate an observed zero-swap check at each forward boundary."""
    try:
        groups = [line.split("::", 1)[1] for line in Path("/proc/self/cgroup").read_text().splitlines()
                  if line.startswith("0::")]
        require(len(groups) == 1 and groups[0].startswith("/") and
                ".." not in Path(groups[0]).parts, "cgroup identity unavailable")
        root = Path("/sys/fs/cgroup").resolve()
        counter = (root / groups[0].lstrip("/") / "memory.swap.current").resolve()
        require(counter.is_relative_to(root), "swap counter outside cgroup root")
        value = int(counter.read_text())
    except Exception:
        value = -1
    gathered = [None] * 6
    dist.all_gather_object(gathered, {"rank": rank, "phase": phase, "swap_bytes": value})
    require(sorted(row["rank"] for row in gathered) == list(range(6)) and
            all(row["phase"] == phase and row["swap_bytes"] == 0 for row in gathered),
            f"zero-swap gate failed at {phase}")


def physical_free_gate(dist, torch, rank: int, phase: str) -> None:
    free_bytes, _ = torch.cuda.mem_get_info(rank)
    gathered = [None] * 6
    dist.all_gather_object(gathered, {"rank": rank, "phase": phase,
                                      "free_bytes": int(free_bytes)})
    require(sorted(row["rank"] for row in gathered) == list(range(6)) and
            all(row["phase"] == phase and row["free_bytes"] >= 2 * 2**30
                for row in gathered), f"physical GPU reserve below 2GiB at {phase}")


def first_exception_receipt(output_dir: Path, rank: int, phase: str,
                            error: BaseException) -> None:
    """Persist the first rank-local failure before any distributed teardown."""
    path = output_dir / f"first_exception_rank_{rank}.json"
    row = {"schema_version": 1, "rank": rank, "phase": phase,
           "utc_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
           "error_type": type(error).__name__,
           "error_message": str(error)[:2048],
           "traceback": "".join(traceback.format_exception(error))[-8192:],
           "source_sha256": sha(Path(__file__)),
           "input_manifest_sha256": replay.INPUT_SHA,
           "action_capture_sha256": replay.ACTION_SHA}
    with path.open("x") as stream:
        json.dump(row, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(output_dir, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def preserve_primary_during_teardown(teardown, primary: BaseException | None) -> None:
    try:
        teardown()
    except BaseException as error:
        if primary is None:
            raise
        print(json.dumps({"event": "teardown_error_after_primary",
                          "error_type": type(error).__name__,
                          "error_message": str(error)[:1024]}), file=sys.stderr, flush=True)


def progress(output_dir: Path, rank: int, phase: str) -> None:
    path = output_dir / f"progress_rank_{rank}.jsonl"
    with path.open("a") as stream:
        stream.write(json.dumps({"rank": rank, "pid": os.getpid(), "phase": phase,
                                 "monotonic_ns": time.monotonic_ns()}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run(output_dir: Path) -> None:
    require(os.environ.get("QAT_LAB_GPU_LEASE") == "1" and
            os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and
            os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1,2,3,4,5",
            "reviewed six-GPU PCI-ordered lease required")
    import torch
    import torch.distributed as dist
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum
    from qat_full_update import verify_rank_device_identity
    from qat_load_probe import model_counts

    rank = int(os.environ["LOCAL_RANK"])
    require(rank in range(6), "six ranks required")
    identity = verify_rank_device_identity(rank)
    require(identity.get("gpu_uuid") == replay.UUIDS[rank], "rank GPU UUID differs")
    torch.cuda.set_device(rank)
    total = torch.cuda.get_device_properties(rank).total_memory / 2**30
    require(replay.PEAK_ESTIMATE_GIB[rank] + 2 <= total,
            "physical VRAM reserve infeasible")
    torch.cuda.set_per_process_memory_fraction(
        replay.ALLOCATOR_CAP_GIB[rank] / total, rank)
    dist.init_process_group("nccl")
    stack_stream = None
    start = time.monotonic()
    phase = "after_dist_init"
    primary = None
    try:
        stack_stream = (output_dir / f"stack_rank_{rank}.txt").open("x")
        faulthandler.register(signal.SIGUSR1, file=stack_stream, all_threads=True)
        progress(output_dir, rank, "after_dist_init")
        phase = "manifest_and_capture"
        require(dist.get_world_size() == 6, "six ranks required")
        payload = [None]
        if rank == 0:
            try:
                require(output_dir.resolve() == MANIFEST.parent.resolve() and
                        all(not (output_dir / f"rank_{i}.json").exists()
                            for i in range(6)) and
                        not (output_dir / "result.json").exists(),
                        "exclusive output path already has trace receipts")
                validate_manifest()
                case = replay.validate_capture()
                require(sha(BASE / "model.safetensors") == replay.BASE_SHA,
                        "packed QAT base differs")
                payload[0] = case
            except Exception as error:
                payload[0] = {"error": f"{type(error).__name__}: {error}"}
        dist.broadcast_object_list(payload, src=0)
        require("error" not in payload[0], str(payload[0].get("error")))
        case = payload[0]
        selected = plan(len(case["prompt"]), len(case["generated"]))
        phase = "load_policy"
        progress(output_dir, rank, phase)
        replay.memory_gate(dist, torch, rank, "before_load", 22.0)
        zero_swap_gate(dist, rank, "before_load")
        physical_free_gate(dist, torch, rank, "before_load")
        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend="sdpa")
        require(policy.config.final_logit_softcapping == 30 and
                policy.config.sliding_window == 1024 and
                policy.config.use_bidirectional_attention == "vision",
                "Gemma4 mask or softcap config differs")
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        policy.eval()
        counts = model_counts(policy)
        require(counts["lora_parameters"] == 43827200 and
                counts["frozen_base_parameters"] == 30697345280 and
                counts["lora_tensor_count"] == 220 and
                policy.lm_head.weight is policy.text_model.embed_tokens.weight,
                "rank32 q/v policy differs")
        lora_b = [parameter for name, parameter in policy.named_parameters()
                  if name.endswith("lora_B.weight")]
        require(len(lora_b) == 110 and all(torch.count_nonzero(
                p.to_local() if hasattr(p, "to_local") else p).item() == 0
                for p in lora_b), "zero adapter differs")
        ids = torch.tensor(case["prompt"] + case["generated"],
                           dtype=torch.long, device="cuda")
        require(ids.numel() == FULL_LENGTH, "frozen full input length differs")
        traces = {}
        for label, length in (("full", FULL_LENGTH),
                              *((f"prefix_{j}", n) for j, n in zip(INDICES, PREFIX_LENGTHS))):
            phase = f"forward_{label}"
            progress(output_dir, rank, phase)
            require(time.monotonic() - start < 1650,
                    "bounded progress deadline exceeded before forward")
            replay.memory_gate(dist, torch, rank, f"before_{label}", 4.0)
            zero_swap_gate(dist, rank, f"before_{label}")
            physical_free_gate(dist, torch, rank, f"before_{label}")
            subset = selected if label == "full" else [row for row in selected
                if row["prefix_input_length"] == length]
            traces[label] = trace_forward(policy, ids[:length], subset, torch)
            progress(output_dir, rank, f"after_{label}")
            zero_swap_gate(dist, rank, f"after_{label}")
            torch.cuda.empty_cache()
            physical_free_gate(dist, torch, rank, f"after_{label}")
        require(sha(RAWMAP) == RAWMAP_SHA, "archived raw-map receipt changed")
        phase = "compare_and_write"
        progress(output_dir, rank, phase)
        rawmap = json.loads(RAWMAP.read_text())
        archived_path = LAB / f"experiments/APV3FIRSTREPLAY0/rank_{rank}.json"
        require(sha(archived_path) == rawmap["rank_report_sha256"][str(rank)],
                "archived learner rank report changed")
        archived = json.loads(archived_path.read_text())["comparison"]["learner_raw_logprobs"]
        rows = []
        for row in selected:
            j = row["action_index"]
            full = traces["full"][j]
            prefix = traces[f"prefix_{j}"][j]
            require(full["target_token_id"] == prefix["target_token_id"] ==
                    case["generated"][j] and
                    full["absolute_target_position"] == prefix["absolute_target_position"] ==
                    row["target_position"], "prefix/full target alignment differs")
            rows.append({**row, "server_raw_logprob": case["server_scores"][j],
                         "archived_full_learner_raw_logprob": archived[j],
                         "full": full, "prefix": prefix,
                         "prefix_minus_full_nats": prefix["selected_raw_logprob"] -
                                                   full["selected_raw_logprob"],
                         "new_full_minus_archived_learner_nats": full["selected_raw_logprob"] - archived[j],
                         "full_minus_server_nats": full["selected_raw_logprob"] -
                                                   case["server_scores"][j],
                         "prefix_minus_server_nats": prefix["selected_raw_logprob"] -
                                                     case["server_scores"][j]})
        peak = torch.cuda.max_memory_reserved(rank) / 2**30
        require(peak <= replay.PEAK_ESTIMATE_GIB[rank],
                "allocator peak exceeds admitted estimate")
        report = {"schema_version": 1, "status": "rank_trace_complete",
                  "rank": rank, "rank_identity": identity,
                  "trace_manifest_sha256": sha(MANIFEST),
                  "input_manifest_sha256": replay.INPUT_SHA,
                  "action_capture_sha256": replay.ACTION_SHA,
                  "base_sha256": replay.BASE_SHA,
                  "attention_backend": "math_sdpa", "optimizer_step": False,
                  "qualified_for_optimizer": False,
                  "action_indices": list(INDICES), "rows": rows,
                  "peak_cuda_reserved_gib": peak}
        path = output_dir / f"rank_{rank}.json"
        with path.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        gathered = [None] * 6
        dist.all_gather_object(gathered, {"rank": rank, "sha256": sha(path)})
        require(sorted(item["rank"] for item in gathered) == list(range(6)),
                "six rank reports missing")
        if rank == 0:
            with (output_dir / "result.json").open("x") as stream:
                json.dump({"schema_version": 1,
                           "status": "diagnostic_complete_parity_still_failed",
                           "rank_reports": gathered,
                           "source_replay_status": "failed_numerical_gate",
                           "optimizer_step": False,
                           "qualified_for_optimizer": False}, stream, indent=2)
                stream.write("\n")
        print(json.dumps({"event": "rank_trace_complete", "rank": rank,
                          "peak_reserved_gib": peak}), flush=True)
        progress(output_dir, rank, "rank_trace_complete")
    except BaseException as error:
        primary = error
        try:
            first_exception_receipt(output_dir, rank, phase, error)
        except BaseException as receipt_error:
            print(json.dumps({"event": "first_exception_receipt_failed",
                              "rank": rank, "phase": phase,
                              "error_type": type(receipt_error).__name__}),
                  file=sys.stderr, flush=True)
        raise
    finally:
        try:
            preserve_primary_during_teardown(dist.destroy_process_group, primary)
        finally:
            if stack_stream is not None:
                faulthandler.unregister(signal.SIGUSR1)
                stack_stream.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
