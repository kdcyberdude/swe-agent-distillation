# Agent harness optimization methods: features that help small models, and fast and sound optimization

Research date: 2026-11-23. Setting assumed: a small open MoE model with reasoning off, 200 tool calls, 32k context with automatic summarization of older turns. Only the system prompt, the YAML agent config (sub-agents, skills, Sequential/Loop agents), the generation config and the budgets can change.

Verification legend: unmarked items were checked against the source in this session. **[UNVERIFIED]** means the item comes from prior knowledge or a search snippet and was not re-read this session.

## Q1. Which harness features measurably improve SWE-bench-style results for small/open models?

### Takeaway
The pairing of harness and model matters more than any single feature. For the same lightweight model, resolve rate varied by up to 44 pp across harnesses, and harness rankings flipped between models (Oct 2026). The best-documented feature effects come from the SWE-agent ACI ablations (GPT-4 Turbo, 2024):
- A bounded file viewer of about 100 lines beat 30 lines and beat the full file.
- Linting or guarded edits helped.
- Summarized search beat iterative search.
- Keeping only the last few observations beat full history.

Each of these was worth 3–6 pp at an 18% baseline. For small models, the biggest failures are repetitive view loops and running out of budget. Simple observation masking matches LLM summarization at about half the cost. Test-time scaling with a verifier (best-of-k plus hybrid execution and learned selection) is the largest single lever, adding about 10–17 pp for 32B models.

### Cited Findings

**SWE-agent ACI ablations** (Yang et al., NeurIPS 2024; GPT-4 Turbo; SWE-bench Lite, 300 tasks; default config scores 18.0%) — [SWE-agent arXiv 2405.15793](https://arxiv.org/html/2405.15793v3)
- Editing:
  - Edit with a linter guard that rejects syntactically broken edits: 18.0%.
  - Edit without linting: 15.0% (−3.0).
  - No edit command: 10.3% (−7.7).
- Search:
  - Summarized search (lists matching files/lines): 18.0%.
  - Iterative search (next/prev through hits): 12.0% (−6.0).
  - No search tools: 15.7% (−2.3).
- File viewer window:
  - 100 lines: 18.0%.
  - 30 lines: 14.3% (−3.7).
  - Full file: 12.7% (−5.3).
- Context:
  - Collapse all but the last 5 observations: 18.0%.
  - Full history: 15.0% (−3.0).
- Demonstrations: removing the demonstration trajectory gives 16.3% (−1.7).
- Shell-only baseline: 11.00% on Lite (7.33% without demonstration), compared with 18.00% for the full ACI.
- Overall results (resolved / cost per resolved instance):
  - SWE-agent with GPT-4 Turbo: 12.47% on full SWE-bench (2,294 tasks), $1.59.
  - SWE-agent with Claude 3 Opus: 10.46% on full, 13.0% on Lite.
  - RAG baseline: 1.31–4.33%.
- Per-instance budget was $4. When the budget ran out, the current edits were auto-submitted.
- "Succeed fast, fail slow":
  - Successful runs had a median of 12 steps and $1.21.
  - Unsuccessful runs averaged 21 steps and $2.52.
  - 93.0% of resolved instances were submitted before the budget ran out, compared with 69.0% of all instances.
- Failure analysis of 248 unresolved Lite trajectories:
  - About 52% were incorrect or overly specific implementations.
  - About 23.4% were cascading failed edits (failed edits that compound).
- Temperature was swept on a 37-instance dev subset. GPT-4 Turbo was best at T=0.0 (15.1% on that subset). Claude 3 Opus tied between T=0.0 and T=0.2.

**Small fine-tuned models in the SWE-agent scaffold** (SWE-smith, May 2025) — [SWE-smith arXiv 2504.21798](https://arxiv.org/html/2504.21798)
- SWE-agent-LM-32B (Qwen2.5-Coder-32B-Instruct base): 40.2% pass@1 on Verified, 30.7% on Lite.
- SWE-agent-LM-7B: 15.2% on Verified.
- Inference settings: T=0.0, 75-step limit.
- Training data: 5,016 Claude 3.7 Sonnet trajectories, capped at 3 trajectories per instance. Over-represented easy instances hurt performance.
- Repetition is a small-model failure signature:
  - More than 25% of the 32B model's trajectories contain a repeated action sequence of length 10 or more, versus under 4% for Claude 3.7 Sonnet.
  - A repeated sequence of length 10 corresponds to an 89% probability of failure.
  - About 73% of the longest repeated sequences are `str_replace_editor view` calls.
- Localization is the dominant failure mode.
- 53% of the 32B model's failures are tied to runtime, cost or step limits. This is rare for Claude.
- Unresolved runs mostly hit the step limit. Even so, 31 instances were resolved only after 40 or more steps (mean 24.9 steps for the 32B model, 29.1 for Claude).
- Simple scaffold interventions reduced repetitive actions but "do not seem to improve resolve rates."

**Harness and model pairing** — [Zhao, Poskitt, Lo, arXiv 2610.32131 (23 Oct 2026)](https://arxiv.org/abs/2610.32131)
- Setup: 3 lightweight open-weight coding models (sizes not stated in the abstract), 6 open-source harnesses, a 100-task Verified subset, 1,800 graded runs.
- For the same model, resolution varied by up to 44 pp across harnesses, and rankings changed across models.
- Tokens per resolved task varied by more than 20× across harnesses.
- The dominant failure mode of a model changes with the harness.

**Bash-only minimal harness**
- mini-SWE-agent is about 100 lines of Python. It has no tool-calling interface (bash only), runs each action in an independent `subprocess.run`, and keeps a linear history.
- It scores ">74%" on Verified with Gemini 3 Pro (Nov 2025).
- The maintainers recommend it for fine-tuning and RL so a model doesn't overfit a scaffold.
- No small-model numbers are given on the landing page.
- Source: [mini-swe-agent docs](https://mini-swe-agent.com/latest/).

**Agentless pipeline (localize, repair, validate)**
- 32.00% on SWE-bench Lite (96 fixes) at about $0.70.
- The pipeline is three fixed phases: hierarchical localization, sampling multiple repair candidates, and validation with regression tests plus generated reproduction tests. The LLM does not choose actions.
- Source: [Agentless arXiv 2407.01489, v2 Oct 2024](https://arxiv.org/abs/2407.01489).
- The model behind the 32% result (GPT-4o) and the earlier 27.33% figure were not re-verified. **[UNVERIFIED]**

**Context management** — [Lindenbauer et al., "The Complexity Trap," arXiv 2508.21433 (Aug 2025, rev. Oct 2025)](https://arxiv.org/html/2508.21433v3)

Setup: SWE-agent on Verified (500 tasks), 250-turn limit.

| Model | Raw history | Observation masking (keep last 10) | LLM summary |
|---|---|---|---|
| Qwen3-32B, non-thinking | 17.0% / $1.12 | 15.0% / $0.55 | 16.0% / $0.50 |
| Qwen3-32B, thinking | 23.0% | 24.6% | 24.8% |
| Qwen3-Coder-480B-A35B (MoE) | 53.4% / $1.29 | 54.8% / $0.61 | 53.8% / $0.64 |
| Gemini 2.5 Flash | 32.8% | 35.6% | 36.0% |
| Gemini 2.5 Flash, thinking | 40.4% | 36.4% | 31.4% |

- Note that summarization *hurt* Gemini 2.5 Flash in thinking mode.
- Settings: summarize N=21 turns at a time and keep the last M=10 verbatim, so summarization starts after 31 turns. Summary calls cost up to 7.2% of instance cost.
- LLM summaries lengthen trajectories. For Gemini Flash, mean length was 52 turns with summaries, 44 with masking and 50 raw. For Qwen3-Coder, summaries made runs about 15% longer than raw.
- The hybrid (mask, then summarize rarely: N=43, M=10) was tested only on Qwen3-Coder-480B, Verified-50: +2.6 pp over raw, 7% cheaper than masking and 11% cheaper than summary.
- OpenHands needed a larger masking window (M=58 rather than 10).

**Test-time scaling with verifiers**
- R2E-Gym (Apr 2025), 32B agent: 34.4% pass@1 on Verified. Execution-based or execution-free verifiers alone saturate around 42–43%. The hybrid verifier reaches 51%. Source: [R2E-Gym arXiv 2504.07164](https://arxiv.org/abs/2504.07164).
- SWE-Gym (Dec 2024, ICML 2025): fine-tuning gives up to +19 pp absolute. With verifier-based selection, open-weight agents reach 32.0% on Verified and 26.0% on Lite. The dataset has 2,438 tasks. Source: [SWE-Gym arXiv 2412.21139](https://arxiv.org/abs/2412.21139).
- SWE-Gym details not re-verified **[UNVERIFIED]**:
  - Qwen2.5-Coder-32B with OpenHands went from about 7.0% to 20.6% on Verified after fine-tuning on 491 trajectories.
  - The 32% figure is best-of-16 with the verifier.
- Coverage versus selection gap ("On Randomness in Agentic Evals", Feb/Mar 2026) — [arXiv 2602.07150](https://arxiv.org/html/2602.07150v2)
  - DeepSWE-preview (32B) with the R2E-Gym scaffold: pass@1 34.4%, pass@5 52.9%, pass^5 15.5%.
  - Devstral-2-123B with nano-agent: pass@1 63.5%, pass@5 76.2%.
  - The largest pass@1 to pass@5 gain was 24.9 pp.
- Other test-time scaling results not re-verified **[UNVERIFIED]**:
  - DeepSWE-preview (Agentica, Jul 2025, 32B RL from Qwen3-32B): 42.2% pass@1 on Verified, about 59% with hybrid test-time scaling at 16 rollouts.
  - Large Language Monkeys (Brown et al., arXiv 2407.21787): DeepSeek-Coder-V2 coverage on Lite rose from 15.9% at 1 sample to 56% at 250 samples.
  - Skywork-SWE-32B: about 38% pass@1, about 47% with test-time scaling.

**Scaffold effect for one model**
- Devstral-2-123B: 63.5% with nano-agent vs 34.9% with the R2E-Gym scaffold.
- Qwen3-32B: 23.9% with R2E-Gym vs 16.4% with nano-agent.
- So the direction of the scaffold effect flips by model. Source: [arXiv 2602.07150](https://arxiv.org/html/2602.07150v2).

**Interaction scaling**
- "Thinking vs. Doing" (NeurIPS 2025, Gemma 3 12B, web agents) argues that more interaction steps is a separate test-time scaling axis from longer reasoning. It trains with an adaptive horizon.
- SWE results and exact horizons were not obtained.
- Source: [arXiv 2506.07976](https://arxiv.org/pdf/2506.07976).

### Inferences
- **File viewer.** For a small model at 32k context, prefer windowed views of about 100 lines over full-file dumps. Full-file views cost 5.3 pp even for GPT-4 Turbo, and small models are worse at long context. Through the system prompt, tell the model to use ranged views and grep -n, not `cat` of whole files.
- **Edits and search.** Guarded edits (lint or compile check after edit; abort if broken) and summarized search output are the cheapest ACI wins. If only the prompt and skills can change, encode them as skills or instructions, for example "after every edit run `python -m py_compile <file>`".
- **Repetition and budget.** Add explicit anti-repetition and budget rules to the prompt. Examples: "Never re-view the same range; if you've viewed it, act." Or "by step ~120 of 200 you must have a candidate patch." The motivation is that repeated view loops predict failure (89% at length 10) and over half of small-model failures are budget exhaustion. The SWE-smith authors saw no resolve gain from simple anti-repetition scaffolding, so this needs to be measured, not assumed.
- **Summarization.** The automatic summarization of older turns may cost slightly and lengthen trajectories compared with masking. If the summarizer config can be tuned, consider a larger verbatim window and rarer summaries (the hybrid). Watch mean turns per episode as a side metric.
- **Test-time scaling.** With 200 tool calls, multiple attempts plus selection probably dominates prompt tweaks on expected gain. A Sequential/Loop agent of the form "attempt → write reproduction test → run → if fail, retry" is the in-harness analogue. Agentless-style validation with reproduction plus regression tests is the cheapest selector.
- **Re-measure per model.** Because harness effects flip across models (up to 44 pp), published ablations from GPT-4-class models are priors, not answers. Every feature has to be re-measured on the target model.

### Gaps
- No published ablation isolates the sub-agents, skills or Sequential/Loop agent constructs for small models on SWE-bench.
- I did not re-verify per-model sizes and per-harness numbers in 2610.32131 (only the abstract was read).
- No direct evidence was found for planning or notes prompts (a "write a plan / scratchpad file" instruction) on small models. Treat this as untested.
- No reproduction-test-first ablation with a small model was retrieved. Agentless ablation numbers were not obtained.
- Moatless Tools, SWE-Search (MCTS) and AutoCodeRover numbers were not fetched this session.

## Q2. Sampling settings (temperature) for agentic coding with small models

### Takeaway
Temperature 0 does not give determinism. Single-run SWE-bench Verified pass@1 still has an SD of about 1–2 pp at T=0 because of inference-engine and environment nondeterminism. For RL-trained small models, T=0 can be catastrophic: DeepSWE-preview drops from 34.4% at T=1.0 to 19.2% at T=0. Use the model vendor's recommended sampling settings unless a paired multi-run test shows otherwise.

### Cited Findings
All figures in the first four bullets come from [arXiv 2602.07150](https://arxiv.org/html/2602.07150v2).
- Setup: 10 runs × 500 Verified tasks per configuration, 60k trajectories in total.
- Qwen3-32B:
  - T=0.6 (vendor default): 23.9 ± 1.4% with R2E-Gym, 16.4 ± 0.7% with nano-agent.
  - T=0.0: 22.3 ± 1.8% and 16.4 ± 1.2%.
- DeepSWE-preview (32B): T=1.0 gives 34.4 ± 1.5% and 31.4 ± 1.0%. T=0.0 gives 19.2 ± 1.5% and 20.4 ± 1.0%.
- Devstral-2 (123B): T=0.2 gives 63.5 ± 1.1%. T=0 gives 63.8 ± 1.6% (no difference).
- Spread and divergence:
  - The single-run min–max range across configurations is 2.2–6.0 pp.
  - Trajectories diverge within the first ~1% of tokens: a median of 5–9 tokens at T>0 and 32–56 tokens at T=0.
- SWE-agent with GPT-4 Turbo was best at T=0 on a 37-instance dev subset. That sweep is too small to be conclusive. Source: [SWE-agent](https://arxiv.org/html/2405.15793v3).
- SWE-smith evaluated its 32B student at T=0.0 ([SWE-smith](https://arxiv.org/html/2504.21798)). The trade-off: R2E-Gym, DeepSWE and test-time scaling methods need T>0 for diverse samples.
- Miller (Anthropic, Nov 2024) advises against lowering temperature just to reduce eval variance, because it can bias the result or shift the variance into question-level means. Source: [arXiv 2411.00640](https://arxiv.org/html/2411.00640v1).

### Inferences
- Tune temperature with paired multi-run comparisons. A 1–2 pp difference is inside single-run noise.
- For an RL-tuned or instruction-tuned small MoE, start from the vendor's recommended T and top_p.
- Low temperature probably increases the repetitive-loop failure of small models. This is not directly measured in the sources; it is consistent with DeepSWE's collapse at T=0.
- If best-of-k selection is used, T>0 is required for diversity.

### Gaps
- No published temperature or top_p sweep for a small MoE with reasoning off on SWE-bench was found.
- No evidence was found on max-tokens-per-turn effects.

## Q3. Making harness and prompt optimization faster and statistically sound

### Takeaway
Use paired, per-task comparisons on the same task set:
- Report per-task differences with McNemar/paired bootstrap and the correlation between configurations.
- Restrict screening to discriminative tasks (pass rate about 30–70%).
- Race candidates with successive halving, dropping losers early.
- Run multiple samples per task, since a single run has an SD of about 1–2 pp on 500 tasks.
- Use reflective, trace-based proposal over Pareto-selected candidates (GEPA-style), which reached higher scores than RL with 35× fewer rollouts.

Expect to need about 9 runs on 500 tasks to detect a 2 pp gain, but only about 1–2 runs for 5 pp.

### Cited Findings

**Statistics** — Miller, "Adding Error Bars to Evals," Nov 2024 ([arXiv 2411.00640](https://arxiv.org/html/2411.00640v1))
- Binary standard error: SE = sqrt(p(1−p)/n). At p = 0.3 and n = 500, SE ≈ 2.0 pp.
- Paired SE: SE_{A−B} = sqrt(Var(s_A − s_B)/n), equivalently sqrt(SE_A² + SE_B² − 2·SE_A·SE_B·ρ). With ρ = 0.5, pairing cuts variance by one third.
- Resampling K answers per question divides the within-question variance by K. With uniform difficulty, K = 2, 4 and 6 cut total variance by 1/3, 1/2 and 5/9; the ceiling is 2/3. Compute the SE over per-question means.
- Sample size: n = (z_{α/2} + z_β)² · (ω² + σ_A²/K_A + σ_B²/K_B) / δ², where ω² = Var(x_A) + Var(x_B) − 2Cov.
  - Example: δ = 3 pp, ω² = 1/9, 80% power gives about 969 questions.
  - Example: n = 198, ρ = 0.5. Going from K = 1 to K = 10 lowers the minimum detectable effect from 13.2% to 7.5%.
- Use clustered SEs when tasks come in groups (for example, many tasks from one repository). Clustering inflated the SE up to about 3× in the paper's examples.

**Runs needed on SWE-bench Verified** (500 tasks, 80% power, p < 0.05) — [arXiv 2602.07150 Table 2](https://arxiv.org/html/2602.07150v2)

| Gain to detect | σ = 0.7 | σ = 1.5 | σ = 1.8 |
|---|---|---|---|
| 1 pp | 8 runs | 36 | 51 |
| 2 pp | 2 | 9 | 13 |
| 5 pp | 1 | 2 | 3 |

The authors recommend multi-run pass@1 and reporting pass@k and pass^k.

**Noisy agent rankings**
- De la Rubia and Pafka (Sep 2026; 584 runs, 6 agents on open-weight endpoints, a single ML-engineering task): run-to-run variation exceeded the differences between pairings. Ranking agents needed tens to more than 100 runs per agent. Prompt caching drove a more than 20× cost difference between agents. Source: [arXiv 2609.33812](https://arxiv.org/abs/2609.33812).
- Other reported noise floors (pass@1 SD) range from 0.87 pp to 4.00 pp, depending on the agent and benchmark subset (100–200 tasks). This comes from a search snippet of [arXiv 2609.30725](https://arxiv.org/pdf/2609.30725). **[UNVERIFIED: snippet only]**

**Choosing discriminative tasks**
- Keeping tasks with 30–70% pass rates cut evaluation tasks by 44–70% while maintaining rank fidelity under scaffold and temporal shift. Source: [arXiv 2603.23749](https://arxiv.org/pdf/2603.23749). **[UNVERIFIED: snippet only]**
- "Agent Psychometrics" (ICLR 2026 workshop) selects tasks near a 50% success probability using IRT difficulty predicted from task features. It reports AUC 0.936 on Verified for unseen LLM-scaffold combinations. Source: [arXiv 2604.00594](https://arxiv.org/html/2604.00594). **[UNVERIFIED: snippet only]**
- PTA-IRT uses historical trajectories to choose calibration subsets and beats IRT baselines at low budgets across four SWE benchmarks. Source: [arXiv 2609.01603](https://arxiv.org/pdf/2609.01603). **[UNVERIFIED: snippet only]**

**Reflective prompt optimization** — GEPA, Agrawal et al., v2 Feb 2026 ([arXiv 2507.19457](https://arxiv.org/html/2507.19457))
- How it works:
  1. Pick a candidate by Pareto sampling: keep every candidate that is best on at least one instance, prune dominated ones, and weight by the number of instances won.
  2. Run it on a small minibatch and collect full traces (reasoning, tool calls, I/O) plus textual evaluator feedback such as compiler errors or failed rubric items.
  3. A reflection LM rewrites one module's prompt.
  4. The new prompt is evaluated on the same minibatch, and only if it improves does it go to the full Pareto validation set.
- Results:
  - With Qwen3-8B, GEPA beat GRPO (24,000 rollouts) by up to about 19–20% (about +6% on average) using up to 35× fewer rollouts. Example: IFBench reached 38.61% after 678 rollouts, versus 35.88% for GRPO after 24k.
  - It beat MIPROv2 everywhere. Aggregate gain on Qwen3-8B was +9.62% vs +2.61%; on GPT-4.1-mini, +12.19% vs +5.64%.
  - Merge (crossover of lineages) adds about 2% in aggregate but hurt Qwen3-8B on IFBench.
  - GEPA's prompts were up to 9.2× shorter than MIPROv2's.
- GEPA was not evaluated on SWE-bench in the text read.

**Racing and bandit methods** (classical references, **[UNVERIFIED this session]**)
- F-Race (Birattari et al., GECCO 2002) and irace (López-Ibáñez et al., 2016, https://iridia.ulb.ac.be/irace/): evaluate all candidates on task blocks sequentially and drop candidates using a Friedman test (a paired, blocked rank test) after each block.
- Successive halving (Jamieson & Talwalkar, AISTATS 2016) and Hyperband (Li et al., JMLR 2018, https://jmlr.org/papers/v18/16-558.html): give each candidate a small budget, keep the top 1/η, multiply the budget by η, and repeat.
- McNemar's test for paired binary outcomes uses only the discordant pairs b (A passes, B fails) and c (the reverse): χ² = (b − c)²/(b + c), or an exact binomial test on b out of b + c.

### Inferences (computed here; not from a source)
- **Required tasks from the discordance rate.** For a paired test on a single run per task, the number of tasks n needed to detect a gain δ is approximately (z_{α/2} + z_β)² · d / δ², where d is the fraction of tasks where the configurations disagree.
  - Two prompts on the same small model typically disagree on about 10–20% of tasks, given the 2–6 pp run-to-run noise.
  - At d = 0.15 and δ = 5 pp with 80% power: n ≈ 7.85 × 0.15 / 0.0025 ≈ 470 task-runs.
  - With 3 samples per task on a 160-task discriminative subset, that is reachable.
  - At δ = 2 pp you need about 2,900 task-runs. Do not chase 1–2 pp prompt gains without that budget.
- **Discriminative subset.**
  - From existing cached baseline episodes (≥3 per task), drop tasks with 0/k or k/k passes.
  - Screen on the remaining intermediate-rate tasks, using per-task pass fraction rather than single binary outcomes.
  - Confirm winners on the full set, because subset selection biases the absolute level and can overfit.
  - Keep a fixed held-out task set for the final claim.
- **Racing schedule.** Propose N candidates in parallel and run each on block 1 (for example, 20 discriminative tasks × 2 samples). After each block, drop candidates that are significantly worse in a paired Friedman/McNemar comparison against the incumbent, or keep the top half (successive halving). Expected cost is about 2–3× a single full evaluation rather than N×.
- **Caching.** Cached baseline episodes are reusable as the "A" arm only if the model weights, serving stack, tools and grading are unchanged. The 2602.07150 nondeterminism result means re-running the incumbent alongside candidates in the same batch is safer, because it controls drift in the server and environment.
- **Reflection input.**
  - Give the reflector failing trajectories alongside contrastive successful trajectories on the same or similar tasks, plus the grader output (failing test names and errors).
  - Do not give it reference patches or verifier internals; per this repository's AGENTS.md, reference fixes must not leak to the acting model, and that extends to prompts written by the optimizer.
  - Use a strong, frontier-class reflection model; the student is small, and GEPA's gains came with a separate reflection LM.
  - Prefer short prompts. GEPA's best prompts were the shortest, and a 32k context penalizes prompt bloat.
- **Optimize on in-loop failure signals.** Repetitive view loops, budget exhaustion and cascading failed edits are measurable per trajectory. Use them as secondary metrics and for minibatch selection, not only resolve rate.

### Gaps
- No published application of GEPA or racing specifically to SWE-bench harness prompts with a small model was found. The transfer is inferred.
- Typical discordance rates between two prompt variants on SWE-bench for small models were not found. 10–20% is an assumption; measure it from paired runs.
- Studies on reflection-model choice (strong vs. same-size reflector) for coding agents were not found this session.
- The IRT and subset-selection papers (2603.23749, 2604.00594, 2609.01603) were seen only as search snippets. Their numbers should be verified before relying on them.
