"""Bounded same-resident-model generation and immediate replay probe.

Six FSDP2 ranks use one frozen #5 FIRST prompt. Rank 0 samples at most four
neutral-policy IDs; every rank scores those IDs at generation and immediately
with the same resident policy's teacher-forced prefix. No HTTP, Docker, update.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from qat_train import BASE, ROOT, init_qat_fsdp2_policy
from replay_v3_first import (ACTION_SHA, BASE_SHA, INPUT_SHA, INPUT, UUIDS,
                             validate_capture, memory_gate)

LAB = ROOT / "grpo_workstation_lab"
MANIFEST = LAB / "experiments/SAMEENG0/manifest.json"
MAX_NEW_TOKENS = 4
SEED = 202609281751
MEAN_LIMIT = 0.02
MAX_LIMIT = 0.10
WALL_LIMIT_SECONDS = 1200
CGROUP_FILE = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")
GENERATION_CONFIG = BASE / "generation_config.json"
NEUTRAL_SAMPLING = {"temperature": 1, "top_p": 1, "top_k": 0, "min_p": 0,
                    "penalties": 0, "watermarking": False}


def file_sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def validate_manifest() -> dict:
    row = json.loads(MANIFEST.read_text())
    require(row.get("id") == "SAMEENG0" and row.get("status") ==
            "cpu_prepared_not_authorized_for_gpu" and
            row.get("max_new_tokens") == MAX_NEW_TOKENS and
            row.get("seed") == SEED and row.get("frozen_input_sha256") == INPUT_SHA and
            row.get("frozen_action_capture_sha256") == ACTION_SHA and
            row.get("base_sha256") == BASE_SHA and
            row.get("sampling") == NEUTRAL_SAMPLING and
            row.get("generation_config_sha256") == file_sha(GENERATION_CONFIG),
            "same-engine manifest or neutral sampling differs")
    pins = row.get("code_sha256") or {}
    names = {"grpo_workstation_lab/adapters/same_engine_generation_probe.py",
             "grpo_workstation_lab/adapters/replay_v3_first.py",
             "grpo_workstation_lab/adapters/qat_train.py",
             "grpo_workstation_lab/adapters/qat_full_update.py",
             "grpo_workstation_lab/adapters/qat_load_probe.py",
             "benchmarks/resum_training.py"}
    require(set(pins) == names, "same-engine source pin set differs")
    for name, expected in pins.items():
        require(file_sha(ROOT / name) == expected, f"same-engine source changed: {name}")
    return row


def validate_frozen_source_files() -> None:
    sources = json.loads(INPUT.read_text())["source_sha256"]
    require("models/gemma-4-31b-it-qat-w4a16-ct/config.json" in sources and
            "models/gemma-4-31b-it-qat-w4a16-ct/tokenizer.json" in sources and
            "models/gemma-4-31b-it-qat-w4a16-ct/chat_template.jinja" in sources,
            "frozen QAT config/tokenizer/template pins missing")
    for name, expected in sources.items():
        require(file_sha(ROOT / name) == expected,
                f"frozen QAT/context source changed: {name}")


def compare_same_engine(emitted: list[float], teacher: list[float]) -> dict:
    require(1 <= len(emitted) == len(teacher) <= MAX_NEW_TOKENS and
            all(type(value) in (int, float) and math.isfinite(value)
                for value in emitted + teacher), "same-engine scores absent or nonfinite")
    signed = [later - original for original, later in zip(emitted, teacher)]
    absolute = [abs(value) for value in signed]
    mean = sum(absolute) / len(absolute)
    maximum = max(absolute)
    return {"signed_delta_definition": "immediate_teacher_forced_minus_emitted_raw_logprob",
            "emitted_raw_logprobs": emitted, "teacher_forced_raw_logprobs": teacher,
            "per_token_signed_delta_nats": signed,
            "mean_absolute_nats": mean, "max_absolute_nats": maximum,
            "within_frozen_diagnostic_limits": mean <= MEAN_LIMIT and maximum <= MAX_LIMIT}


def stop_ids() -> set[int]:
    base = json.loads((BASE / "config.json").read_text())
    generation = json.loads(GENERATION_CONFIG.read_text())
    ids = generation.get("eos_token_id")
    base_ids = base.get("eos_token_id")
    require(isinstance(ids, list) and bool(ids) and
            all(type(value) is int and value >= 0 for value in ids) and
            isinstance(base_ids, list) and
            set(base_ids).issubset(set(ids)) and
            sorted(set(ids)) == sorted(json.loads(MANIFEST.read_text())["eos_ids"]),
            "local generation/config EOS IDs differ")
    return set(ids)


def summary(rows: list[dict]) -> dict:
    require(len(rows) == 6 and sorted(row["rank"] for row in rows) == list(range(6)),
            "six rank receipts required")
    okay = all(row["score_pass"] is True and row["identical_generated_ids"] is True
               for row in rows)
    return {"schema_version": 1,
            "status": "passed_bounded_diagnostic" if okay else "failed_same_engine_gate",
            "same_engine_manifest_sha256": file_sha(MANIFEST),
            "frozen_input_sha256": INPUT_SHA, "frozen_action_capture_sha256": ACTION_SHA,
            "rank_results": rows, "v3_matrix_qualified": False,
            "long_context_qualified": False, "optimizer_step": False,
            "qualified_for_optimizer": False}


def swap_counter_path() -> Path:
    rows = [line.split("::", 1)[1] for line in CGROUP_FILE.read_text().splitlines()
            if line.startswith("0::")]
    require(len(rows) == 1 and rows[0].startswith("/") and ".." not in
            Path(rows[0]).parts, "current process cgroup unavailable")
    path = (CGROUP_ROOT / rows[0].lstrip("/") / "memory.swap.current").resolve()
    require(path.is_relative_to(CGROUP_ROOT.resolve()) and path.is_file(),
            "current process cgroup swap counter unavailable")
    return path


def swap_counter_bytes() -> int:
    return int(swap_counter_path().read_text())


def cgroup_zero_swap() -> None:
    require(swap_counter_bytes() == 0, "cgroup swap must remain zero")


def host_headroom_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise ValueError("MemAvailable unavailable")


def progress_gate(dist, step: int, start: float) -> None:
    """Abort together at a common boundary before the next FSDP forward."""
    local = {"step": step, "elapsed_seconds": time.monotonic() - start,
             "host_available_gib": host_headroom_gib(),
             "swap_bytes": swap_counter_bytes()}
    rows = [None] * 6
    dist.all_gather_object(rows, local)
    require(all(row["step"] == step and
                row["elapsed_seconds"] < WALL_LIMIT_SECONDS and
                row["host_available_gib"] >= 40 and row["swap_bytes"] == 0
                for row in rows), "coordinated wall/RAM/zero-swap gate failed")


def neutral_logprobs(policy, prefix_ids):
    """Raw Gemma4 softcapped logprobs before neutral sampling transforms."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        hidden = policy(prefix_ids.unsqueeze(0)).squeeze(0)
    logits = policy.lm_head(hidden[-1:]).float().squeeze(0)
    logits = torch.tanh(logits / 30.0) * 30.0
    values = torch.log_softmax(logits, dim=-1)
    del hidden, logits
    require(bool(torch.isfinite(values).all().item()), "nonfinite raw next-token logits")
    return values


def teacher_score(policy, prefix_plus_token, resum) -> float:
    """Score the chosen last token through the same learner loss path."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        hidden = policy(prefix_plus_token.unsqueeze(0)).squeeze(0)
    position = torch.tensor([len(prefix_plus_token) - 1], device="cuda", dtype=torch.long)
    value = resum.selected_logprobs(hidden, policy.lm_head, prefix_plus_token,
                                     position, chunk_size=1, softcap=30)
    result = float(value.float().item())
    del hidden, value
    require(math.isfinite(result), "nonfinite teacher-forced raw score")
    return result


def run(output_dir: Path) -> None:
    require(os.environ.get("QAT_LAB_GPU_LEASE") == "1" and
            os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and
            os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1,2,3,4,5",
            "parent six-GPU PCI-ordered lease required")
    import torch
    import torch.distributed as dist
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum
    from qat_full_update import verify_rank_device_identity
    from qat_load_probe import model_counts

    rank = int(os.environ["LOCAL_RANK"])
    require(rank in range(6), "exactly six ranks required")
    identity = verify_rank_device_identity(rank)
    require(identity["gpu_uuid"] == UUIDS[rank], "physical GPU UUID differs")
    torch.cuda.set_device(rank)
    total_gib = torch.cuda.get_device_properties(rank).total_memory / 2**30
    peak_estimate = 23.0 if rank in (0, 1, 5) else 21.0
    cap = 22.0 if rank in (0, 1, 5) else 20.0
    require(peak_estimate + 2.0 <= total_gib, "physical peak plus reserve infeasible")
    torch.cuda.set_per_process_memory_fraction(cap / total_gib, rank)
    dist.init_process_group("nccl")
    start = time.monotonic()
    try:
        require(dist.get_world_size() == 6, "six ranks required")
        payload = [None]
        if rank == 0:
            try:
                require(all(not (output_dir / f"rank_{i}.json").exists()
                            for i in range(6)) and not (output_dir / "result.json").exists(),
                        "same-engine output already exists")
                validate_manifest()
                case = validate_capture()
                validate_frozen_source_files()
                eos = stop_ids()
                require(file_sha(BASE / "model.safetensors") == BASE_SHA,
                        "local packed QAT base changed")
                require(host_headroom_gib() >= 160, "host RAM headroom too low")
                cgroup_zero_swap()
                payload[0] = {"prompt": case["prompt"], "eos_ids": sorted(eos)}
            except Exception as exc:
                payload[0] = {"error": f"{type(exc).__name__}: {exc}"}
        dist.broadcast_object_list(payload, src=0)
        require("error" not in payload[0], str(payload[0].get("error")))
        memory_gate(dist, torch, rank, "before_load", 22.0)
        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend="sdpa")
        require(policy.config.final_logit_softcapping == 30,
                "Gemma4 softcap differs")
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        policy.eval()
        counts = model_counts(policy)
        require(counts["frozen_base_parameters"] == 30697345280 and
                counts["lora_parameters"] == 43827200 and
                counts["lora_tensor_count"] == 220 and
                policy.lm_head.weight is policy.text_model.embed_tokens.weight,
                "rank32 q/v policy counts or tied head differ")
        lora_b = [parameter for name, parameter in policy.named_parameters()
                  if name.endswith("lora_B.weight")]
        require(len(lora_b) == 110 and all(torch.count_nonzero(
                parameter.to_local() if hasattr(parameter, "to_local") else parameter
                ).item() == 0 for parameter in lora_b),
                "zero-adapter B state differs")
        memory_gate(dist, torch, rank, "before_generation", 6.0)
        ids = torch.tensor(payload[0]["prompt"], dtype=torch.long, device="cuda")
        generator = torch.Generator(device="cuda").manual_seed(SEED) if rank == 0 else None
        eos_ids = set(payload[0]["eos_ids"])
        emitted, teacher, generated = [], [], []
        with torch.no_grad():
            for step in range(MAX_NEW_TOKENS):
                progress_gate(dist, step, start)
                values = neutral_logprobs(policy, ids)
                selected = [None]
                if rank == 0:
                    token = int(torch.multinomial(values.exp(), 1,
                                                  generator=generator).item())
                    selected[0] = token
                dist.broadcast_object_list(selected, src=0)
                token = selected[0]
                require(type(token) is int and 0 <= token < values.numel(),
                        "sampled token ID invalid")
                emitted.append(float(values[token].item()))
                del values
                ids = torch.cat((ids, torch.tensor([token], dtype=torch.long, device="cuda")))
                generated.append(token)
                teacher.append(teacher_score(policy, ids, resum))
                torch.cuda.empty_cache()
                memory_gate(dist, torch, rank, f"after_token_{step + 1}", 4.0)
                if token in eos_ids:
                    break
        progress_gate(dist, len(generated), start)
        emitted_by_rank = [None] * 6
        dist.all_gather_object(emitted_by_rank, emitted)
        comparison = compare_same_engine(emitted, teacher)
        cross_rank0 = compare_same_engine(emitted_by_rank[0], teacher)
        report = {"schema_version": 1, "rank": rank, "rank_identity": identity,
                  "same_engine_manifest_sha256": file_sha(MANIFEST),
                  "frozen_input_sha256": INPUT_SHA, "base_sha256": BASE_SHA,
                  "seed": SEED, "sampling": {"temperature": 1, "top_p": 1,
                                            "top_k": 0, "min_p": 0},
                  "generated_token_ids": generated,
                  "finish_reason": "eos" if generated[-1] in eos_ids else "length_cap",
                  "same_resident_policy_object": True, "root_fsdp_forward": True,
                  "math_sdpa": True, "final_logit_softcap": 30,
                  "same_rank_generation_teacher_comparison": comparison,
                  "rank0_behavior_teacher_comparison": cross_rank0,
                  "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved(rank) / 2**30,
                  "elapsed_seconds": time.monotonic() - start,
                  "optimizer_step": False, "qualified_for_optimizer": False}
        with (output_dir / f"rank_{rank}.json").open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        rank_row = {"rank": rank,
                    "same_rank_score_pass": comparison["within_frozen_diagnostic_limits"],
                    "rank0_behavior_score_pass": cross_rank0["within_frozen_diagnostic_limits"],
                    "score_pass": comparison["within_frozen_diagnostic_limits"] and
                                  cross_rank0["within_frozen_diagnostic_limits"],
                    "generated_token_ids": generated,
                    "rank_report_sha256": file_sha(output_dir / f"rank_{rank}.json")}
        gathered = [None] * 6
        dist.all_gather_object(gathered, rank_row)
        same_ids = all(row["generated_token_ids"] == gathered[0]["generated_token_ids"]
                       for row in gathered)
        for row in gathered:
            row["identical_generated_ids"] = same_ids
        result = summary(gathered)
        if rank == 0:
            with (output_dir / "result.json").open("x") as stream:
                json.dump(result, stream, indent=2)
                stream.write("\n")
        print(json.dumps({"event": "rank_complete", "rank": rank,
                          "generated_count": len(generated),
                          "score_pass": rank_row["score_pass"],
                          "peak_reserved_gib": report["peak_cuda_reserved_gib"]}), flush=True)
        require(result["status"] == "passed_bounded_diagnostic",
                "same-engine bounded diagnostic gate failed")
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
