# External SFT data

Prepare external software-engineering traces for Gemma while holding all 129 IDs in [`task_ids.json`](../task_ids.json) out of this SFT effort. The older `resum_task_splits.json` belongs to a separate experiment; do not import its protected tasks, rollouts, patches, or summaries into this corpus.

## Admission and supervision

- `admission.py` checks IDs, repository aliases, issue/PR numbers, commits, exact issue/title/patch matches, and protected prompt content. Split by whole repository and deduplicate overlapping source tasks before sampling.
- `build_seed.py` pins NVIDIA Open-SWE-Traces shards and requires successful Python traces with usable per-repository licenses. Published resolution labels have not been independently regraded locally; keep provenance review before expanding sources.
- `audit_similarity.py` adds a lexical near-duplicate screen against protected issue text. This is not proof against paraphrases or copied code fragments.
- `prepare_windows.py` uses the local Gemma tokenizer/template. Each row's `loss_start` marks the final assistant message target, including its tool call. Set earlier labels to `-100`; prior assistant/tool history is conditioning, not additional supervised targets.
- Preserve exact token/mask/source hashes and the recorded dropped-history count. Teacher reasoning fields and reference fixes are not copied into SFT rows.
- `sample_epoch.py` accepts optional feedback only from the external validation split, bound to its SHA-256. Protected evaluation outcomes must not drive this adaptive training loop.

The [evaluation taxonomy](../eval_129_taxonomy.md) and [dataset inventory](../training_dataset_inventory.md) are optional coverage/source references. Taxonomy labels derived from reference metadata are aggregate planning aids, not admissible task-level training inputs.

## Rebuild

Run from the repository root. Builders with inline dependencies use `uv`; tokenizer preparation uses the existing benchmark environment. Downloaded traces, large JSONL files, and their reports stay under ignored `data/sft_seed/`. The seed builder may download its pinned source shards.

```sh
uv run --no-project benchmarks/sft_data/build_seed.py --output data/sft_seed
uv run --no-project benchmarks/sft_data/audit_similarity.py \
  --train data/sft_seed/train.jsonl --validation data/sft_seed/validation.jsonl \
  --report data/sft_seed/near_duplicate_report.json
uv run --no-project python benchmarks/sft_data/sample_epoch.py \
  --train data/sft_seed/train.jsonl --validation data/sft_seed/validation.jsonl \
  --output data/sft_seed/epoch_000.jsonl --report data/sft_seed/epoch_000_report.json
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/sft_data/prepare_windows.py \
  --input data/sft_seed/epoch_000.jsonl --output data/sft_seed/epoch_000_windows.jsonl \
  --report data/sft_seed/epoch_000_windows_report.json
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/sft_data/prepare_windows.py \
  --input data/sft_seed/validation.jsonl --output data/sft_seed/validation_windows.jsonl \
  --report data/sft_seed/validation_windows_report.json
```

Inspect the generated reports for source revisions, admitted/rejected counts, split identity, token lengths, hashes, and mask checks. Historical category-pilot reports and source screens remain local records; their old counts do not describe a newly rebuilt corpus.

## Train and evaluate

Use the [training-performance entrypoints](../training_perf/README.md) for SFT. `resum_training.py` is segmented GRPO and does not implement this SFT supervision contract. Validate on external held-out tasks; teacher-forced NLL is an early diagnostic, not proof of agent task improvement.

Freeze checkpoint, prompt, harness, decoding, and sampling policy before the protected 129-task evaluation. Repeated selection against those outcomes turns the holdout into development data even without gradient exposure. Report strict grader results separately from environment-exclusion results.

```sh
uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest benchmarks/sft_data
```
