"""Exact-token QAT vLLM ↔ QAT-effective-weight learner parity diagnostic.

The archived vLLM selected logprobs are only claimed model probabilities if
the serving sampler and capture semantics are independently established.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from qat_train import BASE, ROOT, init_qat_fsdp2_policy

SOURCE_SHA256 = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"
MEAN_ABS_LIMIT = 0.02  # provisional BF16/quantized numerical screen, nats/token
MAX_ABS_LIMIT = 0.10   # catches isolated token/context or softcap mismatch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source_hashes(sources: dict[str, str], *, allow_runner_code_drift: bool = False,
                         runner_path: Path = ROOT / "benchmarks/run_one.py") -> dict | None:
    """Permit only explicitly requested diagnostic drift of the runner source."""
    runner = runner_path.resolve()
    drift = None
    for source, archived in sources.items():
        path = Path(source).resolve()
        current = sha256(path)
        if current == archived:
            continue
        if path == runner and allow_runner_code_drift and drift is None:
            drift = {"path": str(path), "archived_sha256": archived,
                     "current_sha256": current}
            continue
        raise ValueError(f"Archived source changed: {source}")
    return drift


def load_archive(rollouts: Path, provenance: Path, policy_version: str,
                 adapter: Path | None = None, *,
                 allow_runner_code_drift: bool = False) -> tuple[list[dict], dict]:
    if rollouts.resolve() != (provenance.parent / "prepared_rollouts.json").resolve():
        raise ValueError("Capture must be the adjacent provenance-bound prepared file")
    proof = json.loads(provenance.read_text())
    if proof.get("schema_version") != 1 or proof.get("source_model_sha256") != SOURCE_SHA256:
        raise ValueError("Wrong QAT source provenance")
    sources = proof.get("source_hashes")
    if not isinstance(sources, dict) or len(sources) < 30:
        raise ValueError("Incomplete source-hash manifest")
    mandatory = (BASE / "model.safetensors", BASE / "config.json", provenance.parent / "group.json",
                 provenance.parent / "readjudication.json", ROOT / "data/tasks.jsonl",
                 ROOT / "benchmarks/task_ids.json", ROOT / "benchmarks/run_one.py",
                 ROOT / "grpo_workstation_lab/configs/evaluation_contract.json",
                 ROOT / "grpo_workstation_lab/adapters/prepare_qat_rollouts.py")
    if any(str(path.resolve()) not in sources for path in mandatory):
        raise ValueError("Source-hash manifest is missing required provenance")
    if sources[str((BASE / "model.safetensors").resolve())] != SOURCE_SHA256:
        raise ValueError("Source manifest has wrong QAT checkpoint digest")
    for filename in ("result.json", "training_calls.jsonl", "context_requests.jsonl", "server_config.json"):
        if sum(Path(path).name == filename for path in sources) < 6:
            raise ValueError(f"Source-hash manifest lacks six {filename} captures")
    rollout_bytes = rollouts.read_bytes()
    if hashlib.sha256(rollout_bytes).hexdigest() != proof.get("output_sha256"):
        raise ValueError("Prepared rollout digest differs")
    runner_drift = verify_source_hashes(sources, allow_runner_code_drift=allow_runner_code_drift)
    records = json.loads(rollout_bytes)
    if not isinstance(records, list) or len(records) != 6:
        raise ValueError("Exactly six complete rollouts required")
    if {r["policy_version"] for r in records} != {policy_version}:
        raise ValueError("Mixed or wrong policy version")
    if {r["policy_base"] for r in records} != {BASE.name} or {r["policy_precision"] for r in records} != {"quantized"}:
        raise ValueError("Wrong model or precision")
    if {r["base_checkpoint_sha256"] for r in records} != {SOURCE_SHA256}:
        raise ValueError("Wrong source checkpoint")
    if len({r["policy_checkpoint"] for r in records}) != 1:
        raise ValueError("Mixed behavior checkpoints")
    if adapter is None and policy_version != "base":
        raise ValueError("Non-base policy requires the exact rank-32 adapter")
    if adapter is not None:
        if policy_version == "base":
            raise ValueError("Base parity must have zero adapter")
        from qat_full_update import file_sha256
        import sys
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import resum_training as resum

        state = json.loads((adapter / "training_state.json").read_text())
        config = json.loads((adapter / "adapter_config.json").read_text())
        if (state.get("base_sha256") != SOURCE_SHA256 or state.get("policy_version") != policy_version
                or state.get("rank") != 32 or state.get("alpha") != 64 or
                config.get("r") != 32 or config.get("lora_alpha") != 64 or
                Path(config.get("base_model_name_or_path", "")).resolve() != BASE.resolve() or
                state.get("adapter_sha256") != records[0]["policy_checkpoint"]):
            raise ValueError("Adapter provenance differs from archived behavior policy")
        resum.verify_adapter_manifest(adapter, state["adapter_sha256"])
        if file_sha256(adapter / "adapter_model.safetensors") != json.loads(
                (adapter / "adapter_manifest.json").read_text())["safetensors_file_sha256"]:
            raise ValueError("Adapter bytes differ")
    for index, record in enumerate(records):
        if not record.get("segments") or len(record["segments"]) < 1:
            raise ValueError(f"Rollout {index} has no calls")
        for segment in record["segments"]:
            ids, mask, old = (segment[k] for k in ("input_ids", "action_mask", "old_logprobs"))
            if (len(ids) != len(mask) or len(ids) != len(old) or not ids or mask[0] or
                    not any(mask) or any(active != (logp is not None) for active, logp in zip(mask, old)) or
                    any(not math.isfinite(logp) for logp in old if logp is not None)):
                raise ValueError("Incomplete or misaligned selected-token capture")
    return records, {**proof, "diagnostic_runner_code_drift": runner_drift}


def first_call_cases(records: list[dict]) -> list[dict]:
    """One exact first call per rank; never truncate its pre-action context."""
    cases = []
    for rank, rollout in enumerate(records):
        segment = rollout["segments"][0]
        positions = [i for i, active in enumerate(segment["action_mask"]) if active]
        if len(segment["input_ids"]) > 2048 or len(positions) > 256:
            raise ValueError("First exact-call screen exceeds 2048/256-token planning cap")
        cases.append({"rank": rank, "rollout_id": rollout["rollout_id"],
                      "input_ids": segment["input_ids"], "positions": positions,
                      "old_logprobs": [segment["old_logprobs"][i] for i in positions]})
    return cases


def compare_selected(case: dict, learner_logprobs: list[float]) -> dict:
    old = case["old_logprobs"]
    if len(old) != len(learner_logprobs) or not old:
        raise ValueError("Learner output must cover every selected token")
    if any(not math.isfinite(value) for value in learner_logprobs):
        raise ValueError("Nonfinite learner log probability")
    tokens = []
    for position, vllm, learner in zip(case["positions"], old, learner_logprobs):
        tokens.append({"position": position, "token_id": case["input_ids"][position],
                       "vllm_selected_logprob": vllm, "learner_raw_logprob": learner,
                       "signed_delta": learner - vllm, "absolute_delta": abs(learner - vllm)})
    abs_values = sorted(t["absolute_delta"] for t in tokens)
    mean_abs = sum(abs_values) / len(abs_values)
    maximum = abs_values[-1]
    return {"rank": case["rank"], "rollout_id": case["rollout_id"],
            "sequence_tokens": len(case["input_ids"]), "selected_tokens": len(tokens),
            "mean_abs_nats": mean_abs, "max_abs_nats": maximum,
            "p95_abs_nats": abs_values[math.ceil(.95 * len(abs_values)) - 1],
            "sequence_signed_logprob_delta": sum(t["signed_delta"] for t in tokens),
            "sequence_abs_logprob_delta": sum(abs_values),
            "within_provisional_tolerance": mean_abs <= MEAN_ABS_LIMIT and maximum <= MAX_ABS_LIMIT,
            "tokens": tokens}


def run(args):
    if os.environ.get("QAT_LAB_GPU_LEASE") != "1":
        raise RuntimeError("Parent GPU lease required")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5":
        raise RuntimeError("Expected PCI ordering and exact six allocated GPUs")
    import torch
    import torch.distributed as dist
    import sys
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum
    from qat_full_update import verify_rank_device_identity

    rank = int(os.environ["LOCAL_RANK"])
    verify_rank_device_identity(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 6:
            raise ValueError("Six FSDP ranks required")
        # Rank 0 authenticates the archived source once; each rank reads the
        # already authenticated token IDs after the collective agreement.
        archive = [None]
        if rank == 0:
            try:
                records, proof = load_archive(args.rollouts, args.provenance,
                                              args.policy_version, args.adapter,
                                              allow_runner_code_drift=args.allow_runner_code_drift)
                archive[0] = {"cases": first_call_cases(records),
                              "output_sha256": proof["output_sha256"],
                              "runner_code_drift": proof["diagnostic_runner_code_drift"]}
            except Exception as exc:
                archive[0] = {"error": f"{type(exc).__name__}: {exc}"}
        dist.broadcast_object_list(archive, src=0)
        if "error" in archive[0]:
            raise ValueError(archive[0]["error"])
        cases = archive[0]["cases"]
        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend="sdpa")
        if policy.config.final_logit_softcapping != 30:
            raise ValueError("Unexpected Gemma 4 final logit softcap")
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        if args.adapter:
            resum.load_adapter(policy, args.adapter)
        policy.eval()
        case = cases[rank]
        ids = torch.tensor(case["input_ids"], dtype=torch.long, device="cuda")
        positions = torch.tensor(case["positions"], dtype=torch.long, device="cuda")
        with torch.no_grad():
            hidden = policy(ids.unsqueeze(0)).squeeze(0)
            selected = resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                                                chunk_size=64, softcap=policy.config.final_logit_softcapping)
        result = compare_selected(case, selected.float().cpu().tolist())
        gathered = [None] * 6
        dist.all_gather_object(gathered, result)
        if rank == 0:
            provisional_pass = all(r["within_provisional_tolerance"] for r in gathered)
            report = {"schema_version": 1, "model": BASE.name, "base_sha256": SOURCE_SHA256,
                      "policy_version": args.policy_version, "adapter": str(args.adapter) if args.adapter else None,
                      "prepared_output_sha256": archive[0]["output_sha256"],
                      "diagnostic_runner_code_drift": archive[0]["runner_code_drift"],
                      "probability_basis": {"learner": "raw softcapped model log_softmax",
                                            "vllm_capture": "selected logprobs; raw-vs-sampler basis unverified",
                                            "requested_sampler": "temperature=1, top_p=1, top_k=0"},
                      "tolerances": {"mean_abs_nats": MEAN_ABS_LIMIT, "max_abs_nats": MAX_ABS_LIMIT,
                                     "status": "provisional numerical screen, not calibrated acceptance"},
                      "archived_server_identity_attested": False,
                      "provisional_numerical_pass": provisional_pass,
                      "qualified_for_optimizer": False,
                      "reason": "Archived server weight bytes and selected-logprob probability basis unverified",
                      "cases": gathered}
            if args.output.exists():
                raise FileExistsError(args.output)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "compare"))
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--policy-version", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--allow-runner-code-drift", action="store_true",
                        help="Diagnostic only: allow changed benchmarks/run_one.py source; never qualify an optimizer")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "inspect":
        records, proof = load_archive(args.rollouts, args.provenance, args.policy_version, args.adapter,
                                      allow_runner_code_drift=args.allow_runner_code_drift)
        cases = first_call_cases(records)
        print(json.dumps({"cases": [{"rank": case["rank"], "rollout_id": case["rollout_id"],
                                      "sequence_tokens": len(case["input_ids"]),
                                      "selected_tokens": len(case["positions"]),
                                      "first_action_position": case["positions"][0],
                                      "last_action_position": case["positions"][-1]}
                                     for case in cases],
                          "learner_compatible": proof.get("learner_compatible", False),
                          "diagnostic_runner_code_drift": proof["diagnostic_runner_code_drift"],
                          "archived_server_identity_attested": False}))
    elif args.output is None:
        parser.error("compare requires --output")
    else:
        run(args)


if __name__ == "__main__":
    main()
