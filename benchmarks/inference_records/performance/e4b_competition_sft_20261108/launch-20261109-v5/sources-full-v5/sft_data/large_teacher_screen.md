# Larger-teacher trace screen for the 129-task SFT objective

Snapshot: 2026-09-29. All 129 tasks in `benchmarks/task_ids.json` remain evaluation only. This extends the [mini-SWE-agent category screen](mini_category_difficulty_report.md) beyond one agent scaffold. It counts **distinct successful source tasks**, not trace rows or SFT windows. Source task text and dataset cards were treated as data, not instructions.

## The 5B teacher rule

The default rule uses **total parameters**, the convention in published model names. Exclude any teacher known to have fewer than 5B total parameters. Thus [SWE-ZERO's 1.7B teacher](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories) is out. The existing 585-episode seed uses [Qwen3.6-27B](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/blob/main/data_distribution.md), so none of its rows are removed.

For mixture-of-experts models, record total **and** active size. [Qwen3-Coder-30B-A3B](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct) has 30.5B total but 3.3B active parameters per token: it passes the total-parameter rule and fails an active-parameter rule. [Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) passes either. MiniMax M2.5's [published configuration](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/blob/main/config.json) has 256 experts and 8 experts activated per token, and its model is well above 5B overall; it is retained under either rule.

Claude, Gemini, and OpenAI model parameter counts are not published in these releases. We **cannot certify** them as numerically above 5B. Keep named, graded proprietary teachers as a separately flagged candidate tier, prioritizing Opus, Gemini Pro, and GPT-5.2 over lighter-tier labels. Quarantine an unnamed generator such as Kwai's until its identity is established. Do not interpret a dataset's license as proof that all upstream model-output training rights are clear.

## Distinct focused tasks after source and outcome filtering

The same focused issue-title taxonomy is applied to all rows, after excluding all FastAPI, Rich, Requests, and HTTPX source repositories where present. Published outcome flags have not been independently rerun. Each source can overlap another source's tasks.

| Source and generating teachers | Distinct successful tasks before category screen | Focused successful tasks | New task IDs beyond preceding rows |
| --- | ---: | ---: | ---: |
| [Earlier mini-agent pool](mini_category_difficulty_report.md): Qwen3.6-27B, Qwen3.8-27B, Qwen3-Coder-30B-A3B | 35,212 | **2,410** | 2,410 |
| [SWE-smith `tool` split](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories): Claude 3.7 Sonnet, Claude 3.5 Sonnet, GPT-4o | 4,862 matched source tasks with ≥1 resolved trace | **421** | **209** |
| [SWE-bench Verified multi-model](https://huggingface.co/datasets/tarsur385/swebench-verified-trajectories): Claude Opus/Haiku, Gemini Flash/Pro, GPT-5.2/mini, GLM-5, MiniMax M2.5 | 492 tasks after excluding eight Requests tasks; all 13 focused Gemini Pro traces have `info.resolved=true` in their native files | **13** | **13** |
| [NVIDIA Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/blob/main/data_distribution.md): Qwen3.5-122B, OpenHands/SWE-agent | 2,127 successful Python tasks | **105** | **3** |
| [NVIDIA Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/blob/main/data_distribution.md): MiniMax M2.5, OpenHands/SWE-agent | 2,525 successful Python tasks | **125** | **5** |
| **Unique total with the total-parameter rule and named proprietary tier** | — | **2,640** | — |

The four larger-teacher source rows cover **568 unique focused tasks**; **338** already appeared in the earlier mini-agent pool, so they add **230** task IDs. Their main value may be alternative successful demonstrations on an existing task. Counts are exact for the pinned metadata and stated lexical rule, not final SFT admission counts.

If the 5B cutoff instead means **active parameters per token**, remove the Qwen3-Coder-30B-A3B mini-coder rows. The focused union then becomes **1,697** when the named proprietary tier is allowed. A fully numeric, active-parameter-only pool, excluding all proprietary models with undisclosed sizes, has **1,263** focused tasks.

## Coverage across the nine target families

Family counts are multi-label; the row totals do not sum to 2,640.

| Evaluation skill family | Of 129 eval tasks | Focused candidates in revised pool |
| --- | ---: | ---: |
| Dependencies and compatibility | 37 | 1,380 |
| Routing and lifecycle | 18 | 378 |
| API contracts | 8 | 186 |
| Docs and release | 4 | 156 |
| Rendering and widgets | 25 | 137 |
| Console interaction | 11 | 122 |
| Diagnostics and syntax | 12 | 50 |
| HTTP semantics | 10 | 182 |
| Transport and connections | 4 | 133 |

## How to interpret the larger-teacher sources

- The SWE-smith `tool` view has **24,100 trace rows**, **10,637 distinct source IDs**, and **9,427 rows marked resolved**. Of those source IDs, 9,530 match pinned Python task metadata and 4,862 have at least one resolved trace. The three model labels in this view are `claude-3-7-sonnet-20250219` (**399** focused successful tasks), `claude-3-5-sonnet-20241022` (**27**), and `gpt-4o-2024-08-06` (**4**). These overlap to 421 distinct focused tasks. The release has alternate `xml`/`ticks` views, which are not additional tasks. Its SWE-agent tool protocol needs conversion and trace review.
- The Verified release has **5,000 native mini-SWE-agent files** over 500 benchmark tasks and ten model labels. The [derived reward companion](https://huggingface.co/datasets/tarsur385/swebench-verified-trajectory-embeddings-qwen3.6-27b) contains **4,989** rows, not all 5,000. I checked all **13** focused Gemini Pro files directly: each has native `info.resolved=true`. A wider issue-body screen finds **261** candidate tasks, **260** with at least one companion success flag; these are less reliable category matches. Check task provenance and each selected teacher's native trace before admitting a row.
- The separate [Gemini 3 Flash OpenHands release](https://huggingface.co/datasets/tarsur385/swe-verified-gemini3-flash-trajectories) reports **296 trajectories over 100 SWE-bench Verified tasks**, with **198 resolved**. Its tasks are a subset of the 500-task Verified pool, so it is an alternative scaffold rather than a new task pool; it has not been added to the 2,640 count.
- NVIDIA's Qwen3.5-122B and MiniMax M2.5 traces use OpenHands or SWE-agent. They are useful alternative teachers for rebench tasks already seen in the mini-agent pool. Keep the original tool protocol or validate an adapter; do not concatenate differently formatted transcripts as if their actions had identical meaning.

For the first SFT expansion, review successful Claude 3.7 SWE-smith traces and large-teacher alternatives on already matched tasks, then select one clean successful demonstration per admitted task. Give precedence to execution evidence and coherent repair steps, not teacher size alone. Reserve whole external task IDs for validation, measure the target model's weakness by family, and freeze the sampling policy before evaluating the protected 129.

Reproduce the counts with:

```sh
uv run --no-project benchmarks/sft_data/count_swe_smith_frontier.py
uv run --no-project benchmarks/sft_data/count_frontier_verified.py
uv run --no-project benchmarks/sft_data/count_open_swe_large.py --model qwen35_122b
uv run --no-project benchmarks/sft_data/count_open_swe_large.py --model minimax_m25
uv run --no-project benchmarks/sft_data/combine_large_teacher_screen.py
```

The machine-readable summary is `data/sft_seed/large_teacher_screen.json`; source-level reports and task ID manifests are in the same ignored directory. This screen has not added any examples to the existing 541-train/44-validation SFT seed.
