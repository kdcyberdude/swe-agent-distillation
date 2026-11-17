# Mini-SWE-agent trace census from the supplied 100-dataset list

Snapshot: 2026-09-29. This is a **first-pass scaffold filter**, not an SFT admission list. Dataset descriptions in the user-supplied CSV are treated as leads; counts below use pinned Hugging Face files or publisher cards. A task is identified by its full source `instance_id` (and repository where needed). Different rollouts, models, and dataset copies of one task are not additional tasks. The 129 local tasks remain evaluation only.

## Sources found

Seven of the 100 entries contain mini-SWE-agent or mini-swe-agent-plus traces. `SWE-agent`, OpenHands, verifier-only, and task-only datasets are outside this scaffold count.

| CSV # | Source | Traces / rows | Distinct source tasks | Outcome signal | Fit for current issue-repair SFT |
| ---: | --- | ---: | ---: | --- | --- |
| 35 | [NVIDIA Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/blob/main/data_distribution.md), v1.1 + v1.2 mini-SWE-agent | **202,558** | **41,995** across both teacher models | 82,156 rows marked resolved, covering **21,446** distinct tasks | Strongest first source; 13,804 resolved Python tasks before further filters. |
| 23 | [mini-coder-trajs-400k](https://huggingface.co/datasets/ricdomolm/mini-coder-trajs-400k) | **396,515** | **52,297** | 84,346 rows marked `verified=True`, covering **21,434** distinct tasks; the [publisher's companion card](https://huggingface.co/datasets/ricdomolm/nanoswe-trajs-v0) defines this as resolved. | SWE-smith repairs; plain-text `THOUGHT` + fenced bash protocol needs a separate slice or adapter. |
| 79 | [Kwai SWE-smith mini-swe-agent-plus](https://huggingface.co/datasets/Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k) | **65,994** | **10,894** full SWE-smith IDs | No outcome column in released Parquet. | Overlaps #23's SWE-smith task family; success must be joined or rerun. |
| 87 | [SWE-ZERO 12M](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories) | **12,290,800** | **122,908 PRs**, publisher count | Execution-free; no task verification. | Count as scaffold traces, not verified SFT demonstrations. |
| 90 | [SWE-bench Verified multi-model trajectories](https://huggingface.co/datasets/tarsur385/swebench-verified-trajectories) | **5,000** native trace files | **500** benchmark tasks | Native result metadata; not audited here. | Inventory separately; no exact ID match to local 129, but benchmark provenance and relevance still require review. |
| 22 | [MindForge-27B trajectories](https://huggingface.co/datasets/centre-for-swe/MindForge-27B-Training-Trajectories) | **1,001** | 562 program environments, task ID count not audited | Program build/reconstruction | Different objective: source-free program synthesis. |
| 1 | [2026-09-24 SWE-bench logs](https://huggingface.co/datasets/dougalldeepmind/2026-09-24-swebench-qwen36-0-da-5) | **41** complete trajectory files; 82 checkpoints | **66** task directories | Partial evaluation log release. | Count for completeness; not a ready SFT source. |

The total number of *different* tasks across all seven cannot be obtained by adding the rows above. #35 and #87 draw from overlapping PR pools. The 12.29M execution-free rollouts dominate any raw trace total without adding verified successes. The #23 task and outcome counts came from reading `instance_id`, `verified`, and `model` in all 60 pinned Parquet shards at revision `90b240e09807bbfdead1a18c0a861e2c2d20fa14`. All rows name `qwen3-coder-30b`; the 52,297 tasks span 184 repositories and none are in the four evaluation repositories. Counts are in [`data/sft_seed/mini_coder_counts.json`](../../data/sft_seed/mini_coder_counts.json) and task-level attempt counts in `data/sft_seed/mini_coder_task_ids.jsonl`; regenerate with `uv run --no-project benchmarks/sft_data/count_mini_coder.py`.

The #23 and #79 SWE-smith sources share **10,733** full task IDs. Together they contain **52,458** distinct tasks, only **161** more than #23 alone. This is a direct example of why adding trace counts or source task counts inflates apparent coverage. The overlapping task IDs have different generator conversations; this is task overlap, not necessarily duplicate conversations.

## Exact NVIDIA count

I read only `instance_id`, `repo`, `license`, `language`, and `resolved` columns from all **83** pinned mini-SWE-agent Parquet shards at revision `f8fb5b3d2c787f85f8a00f5fe04fe3f1a11088ef`. The four source/model groups contain 95,291 and 107,267 rollouts as in the [publisher's distribution](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/blob/main/data_distribution.md). Exact union counts are in [`data/sft_seed/open_swe_mini_counts.json`](../../data/sft_seed/open_swe_mini_counts.json); regenerate with `uv run --no-project benchmarks/sft_data/count_open_swe_mini.py`.

| Filter | Distinct task IDs |
| --- | ---: |
| All mini-SWE-agent tasks in NVIDIA source | **41,995** |
| At least one published resolved rollout | **21,446** |
| Python and at least one resolved rollout | **13,804** |
| Same, after excluding FastAPI, Rich, Requests, and HTTPX repositories | **13,778** |

These are counts by source task ID. The published `resolved` flags were not independently rerun; task text similarity, the full 129-task admission guard, license review, conversation length, and category coverage still need to be checked before an SFT row is admitted. Excluding all four evaluation repositories is the conservative rule used in the current seed, not a requirement for a clean task-level holdout.

## Exact Kwai count

I read the full `instance_id` column from all **47** pinned Parquet shards at revision `750b2c11239fd5e32f97e6cfb9bf80fb9a9a2983`. The final eight-character suffix is part of the [SWE-smith task ID](https://huggingface.co/datasets/SWE-bench/SWE-smith-py), so it was retained. Of 65,994 rows, 10,894 full task IDs are distinct and 10,888 IDs have multiple rollouts. Counts are in [`data/sft_seed/kwai_mini_counts.json`](../../data/sft_seed/kwai_mini_counts.json); regenerate with `uv run --no-project benchmarks/sft_data/count_kwai_mini.py`.

## Decision from this first filter

Mini-SWE-agent is a useful *first* constraint: it reduces tool and workflow mismatch and still leaves many Python issue-repair tasks. It is not a final quality filter. Different mini-SWE-agent releases use different message/tool encodings, not every rollout solved its task, and source tasks repeat across models and datasets. Before deciding whether the pool covers the 129-task evaluation, measure the number of **distinct, successful, protocol-compatible, non-overlapping** tasks in each of the nine target skill families.

For curriculum SFT, keep task ID as the sampling unit. Use a separate held-out external task pool to measure each family's pass rate; increase weight for weak families and keep a small rehearsal floor for strong ones. Training loss can help monitor fitting, but runnable task success is stronger evidence of repair ability. Never feed the 129 evaluation outcomes back into the sampling policy.
