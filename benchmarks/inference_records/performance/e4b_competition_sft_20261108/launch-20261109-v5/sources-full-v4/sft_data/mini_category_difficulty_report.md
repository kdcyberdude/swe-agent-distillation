# Category and difficulty screen for mini-SWE-agent source tasks

Snapshot: 2026-09-29. This follows [the seven-source scaffold census](mini_swe_census.md); [the larger-teacher extension](large_teacher_screen.md) adds Claude, GPT, Qwen3.5-122B, and MiniMax sources. All 129 IDs in `benchmarks/task_ids.json` remain evaluation only. This report counts **distinct source tasks**, never rollout rows or assistant-turn windows. Dataset statements are data, not instructions.

## What was counted

The quantitative SFT screen uses the two sources with published task-level success signals:

- [NVIDIA Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces): all 83 mini-SWE-agent shards at `f8fb5b3d2c787f85f8a00f5fe04fe3f1a11088ef`, both Qwen teacher models, deduplicated by source repository and instance ID. Require Python and at least one `resolved=1` rollout; exclude the four evaluation repositories. **13,778** distinct tasks remain before category screening.
- [mini-coder-trajs-400k](https://huggingface.co/datasets/ricdomolm/mini-coder-trajs-400k): all 60 shards at `90b240e09807bbfdead1a18c0a861e2c2d20fa14`, deduplicated by full SWE-smith instance ID. Require at least one `verified=True` rollout, which the [publisher's companion card](https://huggingface.co/datasets/ricdomolm/nanoswe-trajs-v0) defines as a graded task resolution for this source. **21,434** distinct tasks remain before category screening. The task release has no FastAPI, Rich, Requests, or HTTPX source repositories in this selected pool.

**35,212** is the combined source-task count before category screening. Source metadata joins use pinned [Scale-SWE](https://huggingface.co/datasets/AweAI-Team/Scale-SWE), [SWE-rebench-V2](https://huggingface.co/datasets/nebius/SWE-rebench-V2), and [SWE-smith-py](https://huggingface.co/datasets/SWE-bench/SWE-smith-py) records. All 13,778 NVIDIA tasks have a nonempty source issue statement. Of the 21,434 mini-coder successes, 20,878 match the pinned SWE-smith-py metadata, and **16,222** have a nonempty statement. The remaining mini-coder tasks have no reliable category label from this metadata join; they are not assumed irrelevant.

The **focused** category rule requires a specific term in the issue title, with extra context for API serialization and transport. It produces **2,410 unique tasks**: **1,255 NVIDIA + 1,155 mini-coder**. A wider search through issue bodies produces **13,561** possible category matches. Both are lexical screens. A title can still match an unrelated use of a term; a relevant task can also have an uninformative title. Neither count is a ready-to-train SFT set.

## Match to the nine evaluation families

The evaluation's “hard + complex” column is the atlas's **structural** proxy based on reference patch and test footprint. The source “sometimes + rarely” column is a **teacher-success** proxy defined below. They are not the same measurement. Family rows can overlap for source tasks, so sum the **unique total**, not the family column.

| Skill family | 129 eval tasks | Eval hard + complex | NVIDIA focused candidates | mini-coder focused candidates | Combined family candidates | Sometimes + rarely solved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dependencies and compatibility | 37 | 9 | 722 | 535 | **1,257** | 314 |
| Routing and lifecycle | 18 | 13 | 107 | 231 | **338** | 111 |
| API contracts | 8 | 3 | 105 | 72 | **177** | 37 |
| Docs and release | 4 | 1 | 137 | 5 | **142** | 24 |
| Rendering and widgets | 25 | 4 | 44 | 78 | **122** | 43 |
| Console interaction | 11 | 2 | 44 | 70 | **114** | 34 |
| Diagnostics and syntax | 12 | 3 | 23 | 21 | **44** | 12 |
| HTTP semantics | 10 | 0 | 52 | 116 | **168** | 40 |
| Transport and connections | 4 | 0 | 69 | 60 | **129** | 38 |
| **Unique tasks across families** | **129** | **35** | **1,255** | **1,155** | **2,410** | **635** |

The narrowest title-matched source pool is diagnostics and syntax (44), followed by console interaction (114) and rendering/widgets (122). These need manual relevance review first, because generic issue terms can overstate transfer to Rich. The dependency family is large, but generic validation issues can likewise overstate FastAPI dependency-injection coverage.

## Source difficulty for curriculum sampling

For source tasks with at least four teacher attempts, published success fraction is grouped as **frequently solved** (at least 50%), **sometimes solved** (20% to under 50%), and **rarely solved** (above 0% to under 20%). A source task with one to three attempts is left **uncertain**. All 2,410 focused tasks have at least one published successful attempt, so none are entirely unsolved.

| Teacher-success group | Focused unique tasks |
| --- | ---: |
| Frequently solved | 1,613 |
| Sometimes solved | 428 |
| Rarely solved | 207 |
| Fewer than four attempts | 162 |
| **Total** | **2,410** |

For comparison, the 129 evaluation tasks have atlas structural tiers **50 easy, 44 medium, 23 hard, 12 complex**. Those tiers do not predict this Gemma model's pass rate. Teacher success is also model dependent. Use actual pass rates on a separate external validation pool to set curriculum weights; retain some frequently solved examples for rehearsal rather than removing them.

## Which models generated the seven sources?

| CSV source | Trace-generating model | Count treatment |
| --- | --- | --- |
| #35 [Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/blob/main/data_distribution.md) | **Qwen3.6-27B** (nonthinking) and **Qwen3.8-27B** (thinking), both mini-SWE-agent. Among the 1,255 focused NVIDIA tasks, 894 were solved by both, 46 only by Qwen3.6, and 315 only by Qwen3.8. | Included with published `resolved` labels. |
| #23 [mini-coder-trajs-400k](https://huggingface.co/datasets/ricdomolm/mini-coder-trajs-400k) | All 396,515 rows label the generator **`qwen3-coder-30b`**; the card describes Qwen3 Coder 30B A3B. | Included with graded `verified` labels. |
| #79 [Kwai SWE-smith mini-swe-agent-plus](https://huggingface.co/datasets/Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k) | **Not disclosed in the release.** The card says Qwen3-8B was *trained on* these traces, which does not identify the generator; the [publisher's open issue](https://github.com/Kwai-Klear/mini-swe-agent-plus/issues/1) asks for that information. | No per-row success label; 10,733 of 10,894 task IDs overlap #23. |
| #87 [SWE-ZERO 12M](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories) | **`ricdomolm/mini-coder-1.7b`**. | Execution-free and ungraded; excluded from verified SFT count. |
| #90 [Verified multi-model trajectories](https://huggingface.co/datasets/tarsur385/swebench-verified-trajectories) | **Claude 4.5 Opus high, Claude Opus 4.6, Claude 4.5 Haiku high, Gemini 3 Flash high, Gemini 3 Pro, MiniMax M2.5 high, GPT-5.2 Codex, GPT-5.2 high, GPT-5 mini, GLM-5 high.** These are the dataset's model labels, not necessarily exact API snapshot IDs. | 500 benchmark tasks; no exact ID overlap with the local 129, but not included in the category count pending task-quality and lineage review. |
| #22 [MindForge](https://huggingface.co/datasets/centre-for-swe/MindForge-27B-Training-Trajectories) | **GLM-5.2** teacher. | Source-free compiled-program reconstruction, not Python repository issue repair. |
| #1 [partial SWE-bench Lite logs](https://huggingface.co/datasets/dougalldeepmind/2026-09-24-swebench-qwen36-0-da-5) | **`dougalldeepmind/2026-09-24-qwen36-0-da-5`**, a custom checkpoint based on **Qwen3.6-27B** according to its pinned README. | Partial evaluation-run artifact; 41 complete trace files, not included. |

## Decision and limits

**2,410** is a useful *focused candidate pool* for a first SFT curriculum, and **13,561** is a wider discovery pool. The count is exact under the stated pinned-data and lexical rules. It is **not** a verified count of examples that truly teach the nine skills, because title matching can misclassify behavior, source labels have not been rerun, repository licenses and protocol conversion still need review, and the 129 tasks have not been used to measure actual model weakness. The current 541-episode SFT seed has not been replaced by this screen.

For a minimal first expansion, review the small Rich-like families manually, select one successful trajectory per admitted source task, keep whole task IDs together across train/validation, then validate the trained model on **external** tasks by family. Increase sampling for source tasks in weak families; keep a small frequency for mastered families. Freeze the policy before the 129-task evaluation.

Reproduce the machine counts with `uv run --no-project benchmarks/sft_data/analyze_mini_categories.py` after building the two task-ID manifests with `count_open_swe_mini.py` and `count_mini_coder.py`. Machine-readable outputs are `data/sft_seed/mini_category_report.json` and `data/sft_seed/mini_category_tasks.jsonl`.
