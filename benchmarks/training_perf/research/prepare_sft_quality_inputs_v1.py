"""Create sealed short31B training and held-out44 fixtures; tokenize only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
PLAN = Path(__file__).with_name("sft-quality-milestone-plan-v1.json")
PLAN_SHA = "c6d3851bd3d986308c233d33cf67c3f0718b2894b1524a5d1c6bc95eb7bfe411"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def token_digest(examples):
    return hashlib.sha256(json.dumps([{k: e[k] for k in
        ("input_ids", "loss_start", "target_tokens")} for e in examples],
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_rows(path):
    with path.open() as stream:
        return [(i, hashlib.sha256(line.encode()).hexdigest(), json.loads(line))
                for i, line in enumerate(stream, 1) if line.strip()]


def identity(source):
    return tuple(source[k] for k in ("dataset_id", "revision", "record_id"))


def disjoint(train, held):
    for fields, label in ((("dataset_id", "revision", "record_id"), "source record"),
                          (("instance_id",), "instance"), (("repo",), "repository")):
        a = {tuple(s[k].casefold().removesuffix(".git") for k in fields) for s in train}
        b = {tuple(s[k].casefold().removesuffix(".git") for k in fields) for s in held}
        if a & b:
            raise ValueError(f"Training/held-out {label} overlap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("sft-quality-preparation-v1"))
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Create-only preparation output already exists")
    if sha(PLAN) != PLAN_SHA:
        raise ValueError("Sealed quality plan changed")
    plan = json.loads(PLAN.read_text())
    paths = [ROOT / relative for relative in (
        "data/sft_seed/train.jsonl", "data/sft_seed/validation.jsonl", "data/sft_seed/report.json",
        "data/sft_seed/epoch_000_windows.jsonl", "data/sft_seed/epoch_000_windows_report.json",
        "data/sft_seed/validation_windows.jsonl", "data/sft_seed/validation_windows_report.json",
        "benchmarks/task_ids.json", "data/tasks.jsonl", "benchmarks/sft_data/admission.py",
        "benchmarks/training_perf/prepare.py", "benchmarks/training_perf/prepare_varying.py",
        "benchmarks/results/training_perf/inputs/sft_e2b_8k_varying_v1.json",
        "benchmarks/results/training_perf/inputs/sft_31b.json")]
    paths += [ROOT / "models" / model / name for model in ("gemma-4-E2B-it", "gemma-4-31b-it")
              for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")]
    for path in paths:
        if sha(path) != plan["source_sha256"][str(path)]:
            raise ValueError(f"Pinned preparation input changed: {path}")
    sys.path.insert(0, str(ROOT / "benchmarks/training_perf"))
    from prepare_varying import AutoTokenizer, load_protected, rejection_reason, tokenize
    data = ROOT / "data/sft_seed"
    train, held = [read_rows(data / name) for name in ("train.jsonl", "validation.jsonl")]
    train_sources = {identity(r["source"]): r["source"] for _, _, r in train}
    held_sources = {identity(r["source"]): r["source"] for _, _, r in held}
    disjoint(list(train_sources.values()), list(held_sources.values()))
    protected = load_protected()
    if len(protected["ids"]) != 129:
        raise ValueError("Protected canonical pool changed")
    selected_train = {}
    for line, digest, row in read_rows(data / "epoch_000_windows.jsonl"):
        if 1024 <= row["token_count"] <= 2048 and row["target_tokens"] >= 32:
            selected_train.setdefault(row["source"]["instance_id"], (line, digest, row))
    train_rows = list(selected_train.values())[:36]
    held_rows = read_rows(data / "validation_windows.jsonl")
    metadata = plan["holdout_guard"]["selected_pilot"]["window_line_metadata"]
    selected_held = [held_rows[m["source_line"] - 1] for m in metadata]
    if len(train_rows) != 36 or len(selected_held) != 44:
        raise ValueError("Expected sealed36 train/44 held-out examples")
    for (line, digest, row), m in zip(selected_held, metadata):
        if (line, digest, row["source"]["instance_id"]) != (m["source_line"], m["source_line_sha256"], m["instance_id"]):
            raise ValueError("Sealed held-out selection changed")
    for group, registry in ((train_rows, train_sources), (selected_held, held_sources)):
        for _, _, row in group:
            if registry.get(identity(row["source"])) != row["source"] or rejection_reason(row, protected):
                raise ValueError("Selected row fails source membership or protected admission")
    disjoint([r["source"] for _, _, r in train_rows], [r["source"] for _, _, r in selected_held])
    encoded, tokenizer_pins = {}, {}
    for label, model in (("e2b", "gemma-4-E2B-it"), ("31b", "gemma-4-31b-it")):
        base = ROOT / "models" / model
        tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        encoded[label] = [tokenize(tokenizer, row) for _, _, row in train_rows + selected_held]
        tokenizer_pins[label] = {name: sha(base / name) for name in
                                ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")}
        del tokenizer
    if encoded["e2b"] != encoded["31b"]:
        raise ValueError("Cross-model token IDs or supervised masks differ")
    examples = []
    for index, (line, digest, row) in enumerate(train_rows + selected_held):
        examples.append({"source": row["source"], **encoded["31b"][index],
            "source_line": line, "source_line_sha256": digest, "example_id": digest,
            "family": row["axes"]["family"], "canonical_task_number": None,
            "evaluation_only": index >= 36})
    existing = json.loads((ROOT / "benchmarks/results/training_perf/inputs/sft_31b.json").read_text())
    if any({k: new[k] for k in old} != old for new, old in zip(examples[:6], existing["examples"])):
        raise ValueError("Short first batch differs from original31B token IDs/masks")
    provenance = {str(path): sha(path) for path in paths}
    common = {"quality_plan_sha256": PLAN_SHA, "preparation_source_sha256": sha(Path(__file__)),
              "provenance": provenance, "tokenizer_references": tokenizer_pins}
    batches = [{"batch_index": i, "examples": examples[i * 6:(i + 1) * 6]} for i in range(6)]
    for batch in batches:
        batch.update(global_input_tokens=sum(len(e["input_ids"]) for e in batch["examples"]),
                     global_target_tokens=sum(e["target_tokens"] for e in batch["examples"]))
    training = {**common, "format": "sft_varying_batches_v1", "model": "gemma-4-31b-it-qat-w4a16-ct",
        "context": "short", "role": "training_only", "batches": batches,
        "source_dataset": str(data / "epoch_000_windows.jsonl"),
        "source_sha256": sha(data / "epoch_000_windows.jsonl"),
        "tokenizer_path": str(ROOT / "models/gemma-4-31b-it"),
        "tokenizer_config_sha256": tokenizer_pins["31b"]["tokenizer_config.json"],
        "tokens_and_masks_sha256": token_digest(examples[:36]),
        "scope": "Frozen external training36; actual continuous31B runtime/quality unmeasured"}
    evaluation = {**common, "format": "sft_quality_eval_v1", "role": "evaluation_only",
        "examples": examples[36:], "global_input_tokens": 74311, "global_target_tokens": 2850,
        "unique_instances": 44, "source_dataset": str(data / "validation_windows.jsonl"),
        "source_sha256": sha(data / "validation_windows.jsonl"),
        "tokens_and_masks_sha256": token_digest(examples[36:]),
        "scope": "Sealed reserved44 teacher-forced quality fixture; never an optimizer/actor input"}
    args.output.mkdir()
    outputs = {}
    for name, document in (("sft_31b_short_varying_quality_v1.json", training),
                            ("sft_quality_holdout44_v1.json", evaluation)):
        path = args.output / name
        with path.open("x") as stream:
            json.dump(document, stream, indent=2); stream.write("\n")
        outputs[str(path)] = sha(path)
    report = {"status": "CPU_INPUTS_VERIFIED_NO_MODEL_OR_QUALITY_SCORES", "outputs_sha256": outputs,
        "train_instances": 36, "heldout_instances": 44, "heldout_repos": 23,
        "training_input_tokens": sum(b["global_input_tokens"] for b in batches),
        "training_target_tokens": sum(b["global_target_tokens"] for b in batches),
        "heldout_input_tokens": 74311, "heldout_target_tokens": 2850,
        "exact_cross_model_ids_masks": True, "first_batch_exact_original31B": True,
        "source_instance_repository_overlap": 0, "protected_count": 129,
        "source_sha256": provenance, "preparation_source_sha256": sha(Path(__file__)),
        "sealed_plan_sha256": PLAN_SHA, "tokenizer_references": tokenizer_pins}
    with (args.output / "preparation-report.json").open("x") as stream:
        json.dump(report, stream, indent=2); stream.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "source_sha256"}))


if __name__ == "__main__":
    main()
