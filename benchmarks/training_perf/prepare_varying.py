"""Freeze six changing SFT batches from existing admitted 7–8k windows."""
import hashlib
import json
from pathlib import Path

from prepare import ROOT, AutoTokenizer, load_protected, rejection_reason


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def record_key(source):
    return tuple(source[k] for k in ("dataset_id", "revision", "record_id"))


def sources(path):
    with path.open() as file:
        return [json.loads(line)["source"] for line in file if line.strip()]


def tokenize(tokenizer, row):
    messages = row["messages"]
    require(messages[-1]["role"] == "assistant", "Expected a complete assistant target")
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    sentinel = "SFT_TARGET_START_" + row["source"]["record_id"].replace("-", "")
    dummy = tokenizer.apply_chat_template(messages[:-1] + [{"role": "assistant", "content": sentinel}],
                                          tokenize=False, add_generation_prompt=False)
    require(dummy.count(sentinel) == 1, "Target boundary is ambiguous")
    prefix = dummy[:dummy.index(sentinel)]
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    preceding = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    require(text.startswith(prefix) and ids[:len(preceding)] == preceding
            and 0 < len(preceding) < len(ids), "Target mask differs from rendered conversation")
    require((len(ids), len(preceding), len(ids) - len(preceding)) ==
            (row["token_count"], row["loss_start"], row["target_tokens"]), "Tokens differ from admitted window")
    return {"input_ids": ids, "loss_start": len(preceding), "target_tokens": len(ids) - len(preceding)}


def main():
    directory = ROOT / "benchmarks/results/training_perf/inputs"
    output = directory / "sft_e2b_8k_varying_v1.json"
    report_path = directory / "sft_e2b_8k_varying_v1-report.json"
    require(not output.exists() and not report_path.exists(), "Varying fixture outputs already exist")
    source = ROOT / "data/sft_seed/epoch_000_windows.jsonl"
    window_report_path = source.with_name("epoch_000_windows_report.json")
    window_report = json.loads(window_report_path.read_text())
    split_report_path = source.with_name("report.json")
    split_report = json.loads(split_report_path.read_text())
    epoch = source.with_name("epoch_000.jsonl")
    train, validation = (source.with_name(name) for name in ("train.jsonl", "validation.jsonl"))
    require(digest(source) == window_report["output_sha256"], "Pinned window dataset changed")
    require(digest(epoch) == window_report["input_sha256"], "Pinned window input episodes changed")
    require(digest(train) == split_report["train_sha256"] and digest(validation) == split_report["validation_sha256"],
            "Pinned training or validation split changed")
    train_sources, validation_sources = sources(train), sources(validation)
    train_records = {record_key(s): s for s in train_sources}
    held_records = {record_key(s) for s in validation_sources}
    held_instances = {s["instance_id"] for s in validation_sources}
    registry = {(s["dataset_id"], s["revision"], s["file"]) for s in split_report["sources"]}
    protected = load_protected()
    require(len(protected["ids"]) == 129, "Protected canonical task set changed")
    candidates, seen = [], set()
    for line_number, line in enumerate(source.open(), 1):
        row = json.loads(line)
        identity = row["source"]["instance_id"]
        if identity in seen or not 7169 <= row["token_count"] <= 8192 or row["target_tokens"] < 32:
            continue
        require(rejection_reason(row, protected) is None, "Existing window fails current admission")
        s = row["source"]
        require(train_records.get(record_key(s)) == s, "Selected source is not the pinned training record")
        require(record_key(s) not in held_records and identity not in held_instances, "Selected source is held out")
        require((s["dataset_id"], s["revision"], s["source_file"]) in registry, "Source revision/file is not registered")
        candidates.append((line_number, hashlib.sha256(line.encode()).hexdigest(), row))
        seen.add(identity)
    require(len(candidates) >= 36, "Need thirty-six unique admitted existing windows")
    selected = candidates[:36]
    tokenizers, tokenizer_evidence = {}, {}
    for label, model in (("e2b", "gemma-4-E2B-it"), ("31b", "gemma-4-31b-it")):
        base = ROOT / "models" / model
        tokenizers[label] = AutoTokenizer.from_pretrained(base, local_files_only=True)
        hashes = {name: digest(base / name) for name in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja")}
        require(hashes["tokenizer_config.json"] == window_report["tokenizer_config_sha256"], "Admitted tokenizer configuration changed")
        tokenizer_evidence[label] = {"path": str(base), "files_sha256": hashes}
    examples, verification = [], []
    for position, (line_number, line_hash, row) in enumerate(selected):
        encoded = {label: tokenize(tokenizer, row) for label, tokenizer in tokenizers.items()}
        require(encoded["e2b"] == encoded["31b"], "Cross-model token IDs or target masks differ")
        examples.append({"source": row["source"], **encoded["e2b"], "source_line": line_number,
                         "source_line_sha256": line_hash, "canonical_task_number": None})
        verification.append({"batch_index": position // 6, "example_index": position % 6,
            "instance_id": row["source"]["instance_id"], "source_line": line_number, "source_line_sha256": line_hash,
            "input_tokens": row["token_count"], "loss_start": row["loss_start"], "target_tokens": row["target_tokens"],
            "rendered_target_boundary_verified": True, "exact_cross_model_token_ids_and_masks": True,
            "admitted_training_record": True, "validation_and_protected_excluded": True, "canonical_task_number": None})
    original_path = directory / "sft_e2b_8k.json"
    original = json.loads(original_path.read_text())["examples"]
    require(all({key: new[key] for key in old} == old for old, new in zip(original, examples[:6])), "First batch differs from original six")
    batches = [{"batch_index": index, "examples": examples[index * 6:(index + 1) * 6]} for index in range(6)]
    for batch in batches:
        batch["global_input_tokens"] = sum(len(e["input_ids"]) for e in batch["examples"])
        batch["global_target_tokens"] = sum(e["target_tokens"] for e in batch["examples"])
    provenance_paths = [source, window_report_path, epoch, train, validation, split_report_path, original_path,
        ROOT / "benchmarks/task_ids.json", ROOT / "data/tasks.jsonl", Path(__file__), Path(__file__).with_name("prepare.py"),
        ROOT / "benchmarks/sft_data/admission.py"]
    provenance = [{"path": str(path), "sha256": digest(path)} for path in provenance_paths]
    document = {"format": "sft_varying_batches_v1", "context": "8k", "model": "gemma-4-E2B-it",
        "source_dataset": str(source), "source_sha256": window_report["output_sha256"],
        "tokenizer_path": tokenizer_evidence["e2b"]["path"],
        "tokenizer_config_sha256": tokenizer_evidence["e2b"]["files_sha256"]["tokenizer_config.json"],
        "tokenizer_references": tokenizer_evidence, "provenance": provenance, "batches": batches,
        "batch_order": "first36 unique admitted eligible instances in existing source order; no new rows or truncation",
        "scope": "changing-batch numerical/throughput diagnostic on external training split; no held-out quality or convergence claim"}
    serialized = json.dumps(document, indent=2) + "\n"
    report = {"status": "VERIFIED", "output": str(output), "output_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        "eligible_unique_instances": len(candidates), "selected_unique_instances": 36, "batches": 6,
        "selection_reason": "Existing dataset has37 eligible distinct instances; select36 for six complete batches without deriving rows",
        "protected_task_count": 129, "protected_and_validation_overlap": 0,
        "canonical_task_numbers": "All129 indexed tasks are protected; external source instance IDs remain unchanged and receive no new task numbers",
        "first_batch_exact_original_inputs_and_masks": True, "tokenizer_references": tokenizer_evidence,
        "global_input_tokens_by_batch": [b["global_input_tokens"] for b in batches],
        "global_target_tokens_by_batch": [b["global_target_tokens"] for b in batches],
        "examples": verification, "provenance": provenance, "scope": document["scope"]}
    with output.open("x") as file:
        file.write(serialized)
    with report_path.open("x") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(output), "report": str(report_path), "output_sha256": report["output_sha256"],
                      "batch_input_tokens": report["global_input_tokens_by_batch"], "batch_target_tokens": report["global_target_tokens_by_batch"]}))


if __name__ == "__main__":
    main()
