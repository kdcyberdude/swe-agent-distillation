"""Render category episodes as assistant-only Gemma SFT windows and dose files."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from admission import write_jsonl
from prepare_windows import build_windows


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def stats(windows: list[dict], episodes: list[dict]) -> dict:
    context = [row["loss_start"] for row in windows]
    length = [row["token_count"] for row in windows]
    target = [row["target_tokens"] for row in windows]
    bins = Counter("0-4k" if n <= 4096 else "4-8k" if n <= 8192 else
                   "8-16k" if n <= 16384 else "16-24k" if n <= 24576 else "24-32k" for n in length)
    return {
        "episodes": len(episodes), "repositories": len({row["source"]["repo"] for row in episodes}),
        "windows": len(windows), "context_tokens_total": sum(context),
        "supervised_tokens_total": sum(target), "full_tokens_total": sum(length),
        "supervised_fraction": round(sum(target) / sum(length), 5) if length else 0,
        "context_tokens_median": percentile(context, .5),
        "context_tokens_p90": percentile(context, .9),
        "full_tokens_median": percentile(length, .5),
        "full_tokens_p90": percentile(length, .9),
        "full_tokens_max": max(length, default=0),
        "target_tokens_median": percentile(target, .5),
        "length_bins": {key: bins[key] for key in ("0-4k", "4-8k", "8-16k", "16-24k", "24-32k")},
        "history_trimmed_windows": sum(row["history_messages_dropped"] > 0 for row in windows),
        "issue_shapes": dict(Counter(row["axes"]["issue_shape"] for row in episodes)),
        "subskills": dict(Counter(row["axes"]["subskill"] for row in episodes)),
        "optimizer_steps_per_epoch_at_global_batch_8": (len(windows) + 7) // 8,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/sft_category_lora"))
    parser.add_argument("--tokenizer", type=Path, default=Path("models/gemma-4-31b-it"))
    parser.add_argument("--max-tokens", type=int, default=32256)
    parser.add_argument("--windows-per-episode", type=int, default=20)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    report = {"tokenizer": str(args.tokenizer), "max_tokens": args.max_tokens,
              "windows_per_episode_target": args.windows_per_episode, "families": {}}
    catalog = []
    for directory in sorted(path for path in args.root.iterdir() if path.is_dir()):
        train_episodes = read_jsonl(directory / "train.jsonl")
        val_episodes = read_jsonl(directory / "validation.jsonl")
        train_windows, train_report = build_windows(directory / "train.jsonl", tokenizer, args.max_tokens,
                                                   args.windows_per_episode)
        val_windows, val_report = build_windows(directory / "validation.jsonl", tokenizer, args.max_tokens,
                                               args.windows_per_episode)
        for split, episodes, windows in (("train", train_episodes, train_windows),
                                         ("validation", val_episodes, val_windows)):
            task_windows = Counter(row["source"]["instance_id"] for row in windows)
            for row in episodes:
                source, axes = row["source"], row["axes"]
                catalog.append({"family": directory.name, "split": split,
                                "instance_id": source["instance_id"], "repo": source["repo"],
                                "subskill": axes["subskill"], "issue_shape": axes["issue_shape"],
                                "title": source["task_text"].splitlines()[0].lstrip("# ").strip(),
                                "teacher_model": source["teacher_model"],
                                "teacher_attempts": source["teacher_attempts"],
                                "teacher_resolved_attempts": source["teacher_resolved_attempts"],
                                "teacher_success_rate": axes["teacher_success_rate"],
                                "teacher_difficulty_proxy": axes["teacher_difficulty_proxy"],
                                "trajectory_id": source["record_id"],
                                "source_file": source["source_file"],
                                "sft_windows": task_windows[source["instance_id"]]})
        write_jsonl(directory / "train_windows.jsonl", train_windows)
        write_jsonl(directory / "validation_windows.jsonl", val_windows)
        ordered = sorted(train_episodes, key=lambda row: hashlib.sha256(
            ("dose_v1\0" + row["source"]["instance_id"]).encode()).hexdigest())
        doses = {}
        for size in (4, 8, len(ordered)):
            if size > len(ordered):
                continue
            name = "full" if size == len(ordered) else str(size)
            selected = {row["source"]["instance_id"] for row in ordered[:size]}
            windows = [row for row in train_windows if row["source"]["instance_id"] in selected]
            if name != "full":
                write_jsonl(directory / f"dose_{name}_train_windows.jsonl", windows)
            doses[name] = {"path": str(directory / ("train_windows.jsonl" if name == "full" else
                                                 f"dose_{name}_train_windows.jsonl")),
                           "tasks": size, "windows": len(windows),
                           "supervised_tokens": sum(row["target_tokens"] for row in windows),
                           "full_tokens": sum(row["token_count"] for row in windows),
                           "steps_per_epoch_global_batch_8": (len(windows) + 7) // 8,
                           "source_task_ids": sorted(selected)}
        report["families"][directory.name] = {
            "train": stats(train_windows, train_episodes),
            "validation": stats(val_windows, val_episodes),
            "train_window_rejections": train_report["skipped"],
            "validation_window_rejections": val_report["skipped"],
            "doses": doses,
        }
        print(directory.name, report["families"][directory.name]["train"]["windows"], flush=True)
    report["tokenizer_config_sha256"] = hashlib.sha256(
        (args.tokenizer / "tokenizer_config.json").read_bytes()).hexdigest()
    (args.root / "window_report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.root / "catalog.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(catalog[0]))
        writer.writeheader()
        writer.writerows(catalog)
    fields = ["family", "dose", "train_path", "validation_path", "train_tasks",
              "validation_tasks", "windows", "supervised_tokens", "full_tokens",
              "steps_per_epoch_global_batch_8"]
    with (args.root / "experiment_matrix.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for family, family_report in report["families"].items():
            for dose, details in family_report["doses"].items():
                writer.writerow({"family": family, "dose": dose,
                                 "train_path": details["path"],
                                 "validation_path": str(args.root / family / "validation_windows.jsonl"),
                                 "train_tasks": details["tasks"],
                                 "validation_tasks": family_report["validation"]["episodes"],
                                 "windows": details["windows"],
                                 "supervised_tokens": details["supervised_tokens"],
                                 "full_tokens": details["full_tokens"],
                                 "steps_per_epoch_global_batch_8": details["steps_per_epoch_global_batch_8"]})


if __name__ == "__main__":
    main()
