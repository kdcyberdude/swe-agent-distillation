# ReSum feasibility for the Gemma SWE agent

**Release recheck, 28 September 2026.** The [official WebResummer source directory](https://github.com/Alibaba-NLP/DeepResearch/tree/main/WebAgent/WebResummer/src) still lists inference, prompts, launch scripts, and evaluation files, with no ReSum-GRPO trainer in that directory. Its [README](https://github.com/Alibaba-NLP/DeepResearch/blob/main/WebAgent/WebResummer/README.md) still says ReSumTool-30B will be released later. This confirms the local work remains an adaptation of the paper's published method rather than an exact run of the authors' trainer or summarizer. The live campaign status is in [resum_experiment_plan.md](resum_experiment_plan.md); the initial assessment below is retained as its dated starting point.

Research checked on 27 September 2026. This is a feasibility assessment and proposed experiment; no model training or benchmark run was launched. Existing runs were inspected without changing their configuration.

**Recommendation:** test summary-based continuation at 32,768 tokens before investing in RL. A small LoRA experiment is a plausible fit for the six requested GPUs. Reproducing the paper's entire training workload on dense Gemma would likely take months at the currently measured inference rates. Neither equal accuracy to 262k nor training throughput has been established.

Assumptions: “SRE agent” refers to this repository's SWE agent; the training target is Gemma 4 31B, with eventual evaluation on the required QAT checkpoint. Hardware estimates use three RTX 5090s and three RTX 4090s, GPUs 0–5. The machine also has a fourth 4090, GPU 6, which is excluded from these estimates.

**Paper and release status**

The supplied URL currently resolves to [ReSum v3, 26 March 2026](https://arxiv.org/html/2509.13313v3). It separates two ideas: periodically replace growing interaction history with a summary, and train the policy to continue effectively from those summaries. The latter, ReSum-GRPO, normalizes final rewards across independent rollouts of the same task and broadcasts each rollout's advantage to all its segments. Tool observations are excluded from the policy loss.

The [official WebResummer directory](https://github.com/Alibaba-NLP/DeepResearch/tree/main/WebAgent/WebResummer) is in Alibaba-NLP/DeepResearch, whose root license is Apache-2.0. Repository tree inspected at revision `f72f75d8c3eb842f2bbbab096a12206ff66e270f`.

| Component | Verified availability |
| --- | --- |
| ReAct and ReSum inference | Released: `react_agent.py`, `summary_utils.py`, prompts, and launch scripts. |
| Evaluation | Released: evaluation scripts and an example input record. |
| ReSum-specific RL trainer/configuration | Not found in the inspected official repository tree. |
| ReSumTool-30B weights | README still says release is forthcoming; public Hugging Face searches returned no model under this name. |
| WebResummer trained checkpoint and exact training artifacts | No matching public checkpoint found; exact sample selection and summarizer training pairs were not located. |
| General training framework | [rLLM](https://github.com/rllm-org/rllm) is open source. Its [advantage-broadcasting documentation](https://rllm-project.readthedocs.io/en/stable/core-concepts/rl-algos/) provides useful building blocks, but does not constitute the authors' complete reproduction recipe. |

These are qualified search findings, not proof that no mirror exists. The [official README](https://github.com/Alibaba-NLP/DeepResearch/blob/main/WebAgent/WebResummer/README.md) is the primary release reference. The author's [clarification in issue 188](https://github.com/Alibaba-NLP/DeepResearch/issues/188) confirms trajectory advantage broadcasting to segments.

Reproducing the inference mechanism is straightforward. Reproducing exact benchmark scores is substantially harder: missing specialized artifacts, a reproduced 30B base agent, external search/page extraction/judging services, and a changing web all matter. Applying the approach to SWE is a new domain experiment. The reported web benchmark gains cannot be assumed for repository repair.

The paper itself does not establish that a smaller context preserves larger-context performance. Table 3 reports BrowseComp Pass@1 of 34.5 at 32k with ReSum versus 42.2 at 128k with ReAct, with different tool budgets across context sizes. That is not a controlled context-only comparison, but it precludes treating 32k as an already demonstrated substitute for 262k.

**What the local evidence says**

The frozen 48-task Gemma QAT / mini-SWE-agent selection has 28 resolved tasks. Recalculation from the current `result.json` files restricted to `focused_tasks.json` gives:

| Measurement | Value |
| --- | ---: |
| Peak prompt above 24,576 tokens | 13 / 48 |
| Peak prompt above 32,768 tokens | 7 / 48 |
| Mean generated tokens per episode | 22,358.7 |
| Median generated tokens per episode | 11,927.5 |
| Longest individual completion | 65,536 tokens |
| Mean episode elapsed time | 917.3 seconds |
| Sum of episode elapsed times | 44,032.3 seconds |

The last quantity is summed episode time, not cluster wall time; episodes ran concurrently and used different GPU groups. These are development measurements with the old context and output settings, not a 32k training benchmark. Peak prompt alone also understates pressure from the next generated response.

`run_one.py` currently asks for 65,536 output tokens and reduces this after context errors; it does not summarize the mini-SWE conversation. Simply changing `--context` to 32768 is insufficient. Some long thinking responses will need to become shorter interactions, which may change quality independently of history compression.

The downloaded [harness guide](../data/HARNESS_README.md) already specifies a 32,768-token serving limit, a single base model, and ADK event compaction. Its documented compaction settings are interval 15, overlap 2, token threshold 32768, and retention 5. This is local documentation, not a fresh confirmation of hosted competition settings: the live Kaggle rules page could not be retrieved. A custom Python hook in mini-SWE is useful for research, but eventual submission must work through the documented declarative ADK interface and its supported compaction mechanism. An external Qwen summarizer is not a deployment assumption for this project.

**First experiment: inference only, 8 tasks and 3 conditions**

Use Gemma QAT and mini-SWE-agent, with fresh isolated workspaces and the same sampling seed, sampling settings, maximum tool calls, timeout, and per-response allowance across conditions. Reuse cached outcomes only as historical reference; rerun the control because output limits are changing.

| Condition | Context | History handling |
| --- | ---: | --- |
| A | 262,144 | Existing append-history behavior |
| B | 32,768 | Preserve system/task plus most recent complete interaction blocks |
| C | 32,768 | Preserve system/task plus structured summary and recent complete interaction blocks |

Use at most 8,192 generated tokens per call, dynamically reduced to fit the actual tokenized prompt plus a safety margin. All thinking counts toward this allowance. Trigger C near 24k prompt tokens or earlier if the next request cannot fit. Target a 2k-token summary with a hard bound on total summary generation; the summarizer request must itself fit the same window. Bound oversized tool outputs in the prompt while retaining complete logs in files. Preserve complete tool-call/result pairs. Keep the Docker workspace and edits intact through compaction.

The summary should retain the issue requirements, exact file paths/symbols, patch state, tests and their outcomes, failed hypotheses, unresolved questions, and next action. It should distinguish observations from guesses. Use the same Gemma base with a separate summary prompt initially; no summarizer training is required to test the mechanism.

Suggested development tasks, using the canonical task index:

| Task | Reason |
| --- | --- |
| #3 `rich_3043` | Short successful control |
| #21 `fastapi_5077` | Short successful control |
| #16 `httpx_3672` | Intermediate context, different repository |
| #4 `fastapi_14873` | Successful trajectory exceeding 32k prompt |
| #8 `requests_7505` | Successful trajectory exceeding 32k prompt |
| #19 `rich_4070` | Large-context unsuccessful trajectory |
| #30 `fastapi_14459` | Successful trajectory with high total generation |
| #2 `rich_3676` | Exposes the existing 65k individual-response behavior |

Twenty-four episodes constitute an engineering smoke test, not an accuracy claim. Require valid tool calls after compaction, persistence of workspace edits, at least two successful consecutive compactions in one trajectory, no context overflow, and no loss of a necessary known fact in the inspected summaries. A forced early trigger can test repeated compaction separately if normal episodes do not exercise it. Record resolution, repeated actions, summary count/size/time, tokenized request length, generated tokens including summaries, and elapsed time.

Expand to all 48 development tasks, with repeated seeds, before accepting a quality tradeoff. Compare C with both A and B; the latter checks whether summarization adds value beyond keeping recent history. Then run a compatibility check through the actual ADK harness. Do not train on these 48 task IDs if they are used to evaluate the modification.

**Second experiment: a genuine training smoke test**

The repository has 76 strictly calibrated tasks outside the 48-task selection. Reserve a separate validation subset before choosing training tasks. A 64-task training set and 12-task validation set are possible from that pool; because these are already part of a development corpus, use independent external tasks for a stronger final generalization claim. A 1,000-distinct-task training run requires additional data.

Start with 8 training tasks, 4 independent rollouts per task, and 4 task groups per optimizer step: 32 rollouts and 2 updates. Generate the second batch using the updated policy. Use tasks whose rollouts produce both passes and failures; all-zero/all-one reward groups have no relative learning signal. Real validation tests, held out from the agent workspace, provide the terminal reward. Do not substitute fabricated rewards to claim learning.

Candidate trainer: rLLM/verl with a custom segmented rollout adapter, or equivalent GRPO infrastructure. Candidate memory layout: BF16 frozen Gemma base with the requested rank-32 LoRA, gradient checkpointing, efficient attention, microbatch one, and FSDP across GPUs 0–5. These were unverified candidates at the time of this initial assessment; [PEFT documents FSDP integration](https://huggingface.co/docs/peft/main/accelerate/fsdp), but that does not prove Gemma 4 plus the selected trainer works at 32k on these cards. Start with a short forward/backward check, then require an actual 32k forward/backward before scaling. Avoid materializing full sequence-by-vocabulary logits unnecessarily.

Use the same numerical base representation for rollout and optimization in the initial RL test. QAT `compressed-tensors` serving support does not demonstrate training support. If training on BF16, adapter loading and quality on the required QAT serving checkpoint are explicit later checks. Keep the summary policy frozen, even if it shares the same underlying base weights. Alternate rollout and optimization phases initially so that duplicate resident model stacks do not exhaust memory.

Required checks:

- Record exact input/output token IDs, rollout-policy log probabilities, segment boundaries, and policy version. Existing aggregate usage logs are insufficient for GRPO.
- Compute advantage once across the original independent rollouts of each task, then broadcast to their segments. Do not recompute reward normalization across unequal numbers of segments.
- Mask system/task text, tool returns, and externally generated summaries from the policy loss. Preserve the actual conditioning seen at every generation; changing reasoning-history formatting can invalidate a naive concatenation of turns.
- Handle zero reward variance without NaNs; verify finite loss, nonzero adapter gradients on informative groups, actual weight changes, and a successful next rollout after weight refresh.
- Save/reload the adapter, run a graded task, verify max per-device memory, and time collection, summarization, grading, update, synchronization, and checkpointing separately.

Passing this establishes pipeline correctness. A larger pilot must still demonstrate a validation benefit. Optional SFT on successful summary-conditioned continuations is a cheaper bootstrap, but would be a distinct experiment from ReSum-GRPO and its backward throughput has not been measured here.

**Hardware feasibility and runtime**

The six requested cards provide nominally 168 GB of aggregate VRAM, distributed across 32 GB and 24 GB devices. The local Gemma config is dense (`enable_moe_block=false`); the paper's 30B model has approximately 3B active parameters. Their similar total parameter counts do not imply similar training cost.

Ordinary full-parameter mixed-precision Adam training at roughly 12–16 bytes per parameter would need about 372–496 GB for 31B parameters before activations. An all-GPU full-parameter run is therefore unsuitable for this six-card budget under that setup. LoRA is the appropriate first candidate. Per-card activation limits and host-staged inter-GPU communication remain relevant even when aggregate weights fit. The [local tuning report](gpu_serving_tuning.md) found no direct peer access and explicitly reports no completed training benchmark.

Paper recipe: 1,000 questions, 4 epochs, 8 rollouts per question, batch 64 questions, around 32,000 complete rollouts and 63–64 large training iterations depending on partial batches. Appendix F.1 reports 1.25 hours per 512-trajectory iteration on **16 × 144 GB GPUs** for WebSailor-30B. That suggests roughly 79–80 hours for those iterations on the authors' setup, excluding any unreported setup/evaluation and separate summarizer data collection/training. GPU model was not specified in that table. It is not a six-GeForce timing estimate.

Our Gemma BF16 short serving trials measured approximately 50.75–107.09 aggregate generated tokens/s. Qwen's 167.33 tokens/s endurance measurement is for another model and should not be used as Gemma training speed. For a provisional calculation only, round the Gemma range to 50–110 tokens/s and use the observed QAT mean of 22,358.7 generated tokens per trajectory. This deliberately combines an existing Gemma workload with BF16 serving measurements; it is a scenario, not a measured 32k rollout rate.

| Workload | Rollouts | Estimated policy generation time only |
| --- | ---: | ---: |
| Training smoke: 8 tasks × 4 samples × 1 pass | 32 | 1.8–4.0 hours |
| Pilot: 16 tasks × 4 samples × 2 epochs | 128 | 7.2–15.9 hours |
| Local run: 64 tasks × 4 samples × 2 epochs | 512 | 28.9–63.6 hours |
| Paper workload: 1,000 tasks × 8 samples × 4 epochs | 32,000 | 75.3–165.6 days |

These exclude separately added summary generation, grading, gradient updates, checkpoint/weight transfer, and scheduling gaps. Serving measurements already include their benchmark's prompt processing, but real agent prompt lengths and cache behavior differ. Shorter replies might reduce the workload; longer resumed trajectories might increase it. No eightfold speedup follows from dividing context capacity by eight.

Practical scheduling allowances, assuming the proposed stack works: several hours for the inference smoke after implementation; about a day for the 32-rollout training smoke; roughly 1–3 days for the 128-rollout pilot; and roughly 3–7 days for the 512-rollout local run. These are provisional reservations with no validated upper bound. The full paper-scale dense-Gemma workload is a months-scale project at the assumed rates, before additional optimization cost. Engineering/debugging time is separate.

For a defensible forecast, measure complete synchronous steps with fresh rollouts, including long segments and mixed reward groups. If each pilot step has B task groups and G rollouts per group:

`steps = epochs * ceil(number_of_training_tasks / B)`

`estimated_total = steps * measured_end_to_end_step_time + evaluation + startup`

Use at least several representative timed steps after warmup, recording how segment count and length evolve. For example, B=4 and G=4 gives 8 steps for the 16-task/two-epoch pilot and 32 steps for the 64-task/two-epoch run: four times the measured pilot duration is the first useful same-workload projection. Changing group size, trajectory budget, base precision, or parallel layout requires a new measurement.
