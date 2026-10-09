"""Freeze six external training windows, checking exact tokenizer and target masks."""
import hashlib
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/sft_data"))
from admission import load_protected, rejection_reason
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", choices=["short", "8k"], default="short")
    args = parser.parse_args()
    minimum, maximum = (1024, 2048) if args.context == "short" else (7168, 8192)
    source = ROOT / "data/sft_seed/epoch_000_windows.jsonl"
    expected = json.loads(source.with_name("epoch_000_windows_report.json").read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != expected["output_sha256"]:
        raise ValueError("Pinned SFT dataset changed")
    rows, tasks = [], set()
    protected = load_protected()
    for line in source.open():
        row = json.loads(line)
        if row["source"]["instance_id"] in tasks or not minimum <= row["token_count"] <= maximum or row["target_tokens"] < 32:
            continue
        reason = rejection_reason(row, protected)
        if reason:
            raise ValueError(reason)
        rows.append(row)
        tasks.add(row["source"]["instance_id"])
        if len(rows) == 6:
            break
    if len(rows) != 6:
        raise ValueError("Need six admitted external training windows")
    output = ROOT / "benchmarks/results/training_perf/inputs"
    output.mkdir(parents=True, exist_ok=True)
    for label, model in [("31b", "gemma-4-31b-it-qat-w4a16-ct"), ("e2b", "gemma-4-E2B-it")]:
        base = ROOT / "models" / model
        tokenizer_base = ROOT / "models/gemma-4-31b-it" if label == "31b" else base
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_base, local_files_only=True)
        if label == "31b" and hashlib.sha256((tokenizer_base / "tokenizer_config.json").read_bytes()).hexdigest() != expected["tokenizer_config_sha256"]:
            raise ValueError("The admitted dataset tokenizer changed")
        examples = []
        for row in rows:
            messages = row["messages"]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            sentinel = "SFT_TARGET_START_" + row["source"]["record_id"].replace("-", "")
            dummy = tokenizer.apply_chat_template(messages[:-1] + [{"role": "assistant", "content": sentinel}],
                                                   tokenize=False, add_generation_prompt=False)
            if dummy.count(sentinel) != 1:
                raise ValueError("Target boundary is ambiguous")
            prefix = dummy[:dummy.index(sentinel)]
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            preceding = tokenizer(prefix, add_special_tokens=False)["input_ids"]
            if not text.startswith(prefix) or ids[:len(preceding)] != preceding or not 0 < len(preceding) < len(ids):
                raise ValueError("Target token mask does not match the rendered conversation")
            if label == "31b" and (len(ids), len(preceding)) != (row["token_count"], row["loss_start"]):
                raise ValueError("31B tokenizer differs from the admitted window")
            examples.append({"source": row["source"], "input_ids": ids, "loss_start": len(preceding),
                             "target_tokens": len(ids) - len(preceding)})
        document = {"source_dataset": str(source), "source_sha256": digest,
                    "tokenizer_path": str(tokenizer_base),
                    "tokenizer_config_sha256": hashlib.sha256((tokenizer_base / "tokenizer_config.json").read_bytes()).hexdigest(),
                    "model": model, "examples": examples,
                    "global_input_tokens": sum(len(e["input_ids"]) for e in examples),
                    "global_target_tokens": sum(e["target_tokens"] for e in examples),
                    "context": args.context,
                    "scope": "bounded-context throughput diagnostic; external training split; no validation/evaluation exposure"}
        suffix = "" if args.context == "short" else "_" + args.context
        with (output / f"sft_{label}{suffix}.json").open("x") as file:
            file.write(json.dumps(document, indent=2) + "\n")
        print(label, "lengths", [len(e["input_ids"]) for e in examples], "targets", [e["target_tokens"] for e in examples])


if __name__ == "__main__":
    main()
