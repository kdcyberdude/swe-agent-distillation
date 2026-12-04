# Automated Optimization Methods for LLM Agent Harnesses (prompts, tools, workflow code)

Research date: 2026-11-23. Figures are copied from primary arXiv papers or official project pages unless marked otherwise. Items marked UNVERIFIED come only from search snippets or secondary summaries.

## 1. What is the "harness care" repository? (Meta-Harness and related harness-optimization systems)

### Takeaway
"Harness care" is almost certainly **Meta-Harness** (Stanford IRIS Lab, repo `stanford-iris-lab/meta-harness`). It is the only well-known repository framed around "end-to-end optimization of model harnesses", and it matches every detail in the brief (Yoonho Lee, Chelsea Finn, a coding-agent proposer with filesystem access to prior code, scores and traces). Its central finding is that the proposer needs **raw execution traces**. Scores plus code, or LLM summaries of traces, lose most of the gain. No repo named "HarnessKit", "harness-evolver" or "harness care" turned up. The closest competitor with code is **Agentic Harness Engineering (AHE)**.

### Cited Findings
**Meta-Harness: identity and method**
- "Meta-Harness: End-to-End Optimization of Model Harnesses", arXiv:2603.28052, submitted 30 Mar 2026. Authors: Yoonho Lee, Roshen Nair, Qizheng Zhang, Kangwook Lee, Omar Khattab, Chelsea Finn. — [arXiv](https://arxiv.org/abs/2603.28052); [HF papers](https://huggingface.co/papers/2603.28052)
- The paper defines a harness as "the code around a fixed base model that decides what to store, retrieve, and show while the model works". The method is an outer-loop search over harness code. — [README](https://raw.githubusercontent.com/stanford-iris-lab/meta-harness/main/README.md)
- **Proposer:** Claude Code (Opus 4.6) with a minimal domain skill.
  - It has no hard-coded parent-selection rule and no fixed template.
  - The filesystem stores every prior candidate's source code, scores and execution traces. The proposer reads them selectively with grep and cat.
  - In the TerminalBench-2 run it read a median of **82 files per iteration**.
  - Each harness is a single-file Python program. — [arXiv HTML](https://arxiv.org/html/2603.28052v1)
- **Diagnostic context and budget:** stored diagnostic context reaches about 10M tokens per evaluation. A typical run evaluates about 60 harnesses over 20 iterations.
  - Text classification: 20 iterations × 2 candidates = 40 candidates.
  - Math retrieval: 40 iterations on a 250-problem search set, 109 candidates.
  - **Total dollar and compute cost is not reported.** — [arXiv HTML](https://arxiv.org/html/2603.28052v1); [commonplace summary](https://zby.github.io/commonplace/sources/meta-harness-end-to-end-optimization-of-model-harnesses)

**Meta-Harness: key insight (feedback ablation, text classification, Table 3)**

| Proposer input | Median accuracy | Best accuracy | Runs beating zero-shot |
|---|---|---|---|
| Scores + code | 34.6 | 41.3 | 26 |
| Scores + code + LLM summaries | 34.9 | 38.7 | 23 |
| Full (scores, code, raw traces) | 50.0 | 56.7 | 39 |

The authors conclude that raw traces let the proposer form causal hypotheses about failures, and that summaries do not recover the lost signal. — [arXiv HTML](https://arxiv.org/html/2603.28052v1)

**Meta-Harness: results**
- **Text classification (GPT-OSS-120B):**
  - Meta-Harness reaches **48.6% using 11.4K context tokens**. ACE reaches 40.9% using 50.8K and MCE 40.0% using 28.5K. That is +7.7 points with about 4× fewer tokens.
  - On 9 held-out datasets: Meta-Harness 73.1% vs ACE 70.2%. — [arXiv HTML](https://arxiv.org/html/2603.28052v1); [HF](https://huggingface.co/papers/2603.28052)
- **Comparison with other optimizers (search set, median / best accuracy):**

  | Optimizer | Median | Best |
  |---|---|---|
  | GEPA | 32.6 | 40.2 |
  | Best-of-N | 34.0 | 44.2 |
  | OpenEvolve | 39.1 | 43.3 |
  | TTT-Discover | 34.1 | 45.6 |
  | Meta-Harness | 50.0 | 56.7 |

  — [arXiv HTML](https://arxiv.org/html/2603.28052v1)
- **Sample efficiency:**
  - Meta-Harness matches the next-best method's final accuracy after about 4 evaluations.
  - It matches OpenEvolve and TTT-Discover with about 10× fewer evaluations and finishes more than 10 points higher.
  - The paper gives **no evaluations-to-match figure for GEPA, TextGrad or ACE.** — [arXiv HTML](https://arxiv.org/html/2603.28052v1)
- **Math retrieval (200 IMO-level problems):**
  - Average pass@1 across 5 held-out models: no retrieval 34.1, BM25 37.5, Meta-Harness 38.8 (+4.7 over no retrieval).
  - Per model, no retrieval → Meta-Harness: GPT-5.4-nano 23.0→31.7; Gemini-3.1-Flash-Lite 28.6→34.9; GPT-OSS-20B 47.6→50.6. — [arXiv HTML](https://arxiv.org/html/2603.28052v1)
- **TerminalBench-2 (89 tasks):**
  - **Opus 4.6:** Meta-Harness **76.4%**, vs Terminus-KIRA 74.7%, Capy 75.3% and ForgeCode 81.8%. The authors could not reproduce ForgeCode from public code, so Meta-Harness ranks #2 among Opus 4.6 agents.
  - **Haiku 4.5:** Meta-Harness **37.6%**, vs Goose 35.5%, Terminus-KIRA 33.7% and Claude Code 27.5%. That is #1 among Haiku 4.5 agents.
  - The discovered change is an environment snapshot injected before the first LLM turn. It gained on 7 of 89 tasks. — [arXiv HTML](https://arxiv.org/html/2603.28052v1)
- **No SWE-bench result** is reported for Meta-Harness in the sections read. — [arXiv HTML](https://arxiv.org/html/2603.28052v1)

**Meta-Harness: caveats**
- TerminalBench-2 search and evaluation use the **same 89 tasks**. The authors ran manual and regex audits for task-specific leakage.
- Only one proposer was studied.
- Compute cost is not reported. — [arXiv HTML](https://arxiv.org/html/2603.28052v1)

**Meta-Harness: repo**
- `stanford-iris-lab/meta-harness` contains a reusable framework, an `ONBOARDING.md` flow and two reference examples (text classification memory search; Terminal-Bench 2.0 scaffold evolution).
  - The onboarding flow has a coding assistant produce a `domain_spec.md`.
  - The proposer wrapper (`claude_wrapper.py`) "must log proposer interactions".
  - The README warns "It has not been tested beyond verifying that it runs."
  - The optimized TB2 harness is in `stanford-iris-lab/meta-harness-tbench2-artifact`. — [README](https://raw.githubusercontent.com/stanford-iris-lab/meta-harness/main/README.md); [arXiv HTML](https://arxiv.org/html/2603.28052v1)

**Agentic Harness Engineering (AHE) — the closest coding-agent competitor**
- arXiv:2604.25850, 29 Apr 2026, from Fudan, Peking University and Shanghai Qiji Zhifeng. Code: github.com/china-qijizhifeng/agentic-harness-engineering. — [arXiv HTML](https://arxiv.org/html/2604.25850v2); [blog](https://shichun-liu.github.io/blog/2026/04/agentic-harness-eng-en/)
- **What it optimizes:** 7 editable component types: system prompt, tool descriptions, tool implementations, middleware, skills, sub-agent configs and long-term memory. The seed is a bash-only agent.
- **The loop:** three agents share GPT-5.4-high.
  - A Code Agent runs the tasks.
  - An Agent Debugger distills trajectories into layered, file-based evidence.
  - An Evolve Agent edits the harness.
  - Each edit carries a manifest of predicted fixes and predicted regressions. These are checked against next-round outcomes, and failed edits are rolled back at file level.
  - The verifier and tracer are read-only to the Evolve Agent. — [arXiv HTML](https://arxiv.org/html/2604.25850v2)
- **Budget:** 10 iterations, k=2 rollouts per task on all 89 TB2 tasks, about 32 hours. No dollar cost is given. Evolution and evaluation use the same tasks (no held-out split for the main result). — [arXiv HTML](https://arxiv.org/html/2604.25850v2)
- **Results:**
  - TB2 pass@1: **69.7 → 77.0**. Codex scores 71.9, TF-GRPO 72.3 and ACE 68.9.
  - SWE-bench Verified transfer: 75.2 → 75.6 (small) with about 12% fewer tokens.
  - Cross-model transfer: +2.3 to +10.1 pp on five other base models. — [arXiv HTML](https://arxiv.org/html/2604.25850v2)
- **Component ablation:**
  - Memory alone +5.6 pp, tools +3.3 pp, middleware +2.2 pp.
  - **System prompt alone −2.3 pp.** Structural components transfer better than prose.
  - Self-attribution of regressions is weak (precision 11.8%, recall 11.1%). Fix predictions are better (33.7% precision, 51.4% recall). — [arXiv HTML](https://arxiv.org/html/2604.25850v2)

**Other harness-level work**
- LangChain improved deepagents-cli from **52.8 to 66.5 on Terminal Bench 2.0** by changing only the harness (system prompt, tools, middleware) with gpt-5.2-codex fixed. This was iterative engineering, not a published automated optimizer. — [LangChain blog](https://langchain.com/blog/improving-deep-agents-with-harness-engineering)
- Many later 2026 harness-evolution papers appeared in search results, but **all are UNVERIFIED (titles only, not read)**:
  - HARBOR: cost-aware Bayesian optimization over harness configuration, arXiv 2604.20938 — [arXiv](https://arxiv.org/pdf/2604.20938)
  - HarnessBank, arXiv 2607.13683 — [arXiv](https://arxiv.org/pdf/2607.13683)
  - Harmony Harness, arXiv 2610.15150. Its evaluator imports an `AgentHarness` entry point. — [arXiv](https://arxiv.org/pdf/2610.15150)
  - Object-Oriented Harness, arXiv 2610.28380 — [arXiv](https://arxiv.org/pdf/2610.28380)
  - Harness-Policy Optimization, arXiv 2610.22791 — [arXiv](https://arxiv.org/pdf/2610.22791)
  - Multi-Task Self-Evolving Harnesses, arXiv 2609.38372 — [arXiv](https://arxiv.org/pdf/2609.38372)

### Inferences
- "Harness care" is most likely a speech or typo rendering of "Meta-Harness" or "harness" plus a repo name. Meta-Harness is the best match by authorship, description and repo.
- AHE's ablation (prompt-only edits hurt) and Meta-Harness's ablation (traces matter) agree on one point. A useful proposer for coding agents must see full trajectories and be allowed to edit structure, meaning tools, middleware, memory and context assembly, not just the prompt text.
- Both headline TB2 results search and test on the same 89 tasks. Their gains (+1.7 pp over KIRA for Meta-Harness Opus; +7.3 pp for AHE) are therefore optimistic estimates of held-out improvement.

### Gaps
- No repo literally named "harness care", "HarnessKit" or "harness-evolver" was found. The user should confirm the name.
- Total compute and dollar cost for Meta-Harness and AHE are not reported.
- The rest of the Meta-Harness paper (last 13K characters) was not read. A SWE-bench experiment, if one exists, would be there.
- The later 2026 harness papers (HARBOR, HarnessBank and others) were not read.

## 2. GEPA and optimize_anything: budgets, minibatches, gains, agent use, noisy or expensive evaluations

### Takeaway
GEPA mutates text components by LLM reflection over traces and per-instance feedback, and selects parents from a per-instance Pareto front. It beats MIPROv2 by about 10–13% aggregate and GRPO by about 10% using up to 35× fewer rollouts. Even so, it typically uses hundreds to thousands of rollouts, **most of them spent on validation**. `optimize_anything` generalizes it to any text artifact, including code, agent architectures and skills. gskill applies it to coding-agent skills at about 300 rollouts.

### Cited Findings
**GEPA paper**
- "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning", arXiv 2507.19457, ICLR 2026 Oral. — [arXiv](https://arxiv.org/pdf/2507.19457); [Berkeley Sky project](https://sky.cs.berkeley.edu/project/gepa/)
- **Mechanics:**
  - An LLM reflects on a module's traces and evaluation feedback and rewrites that module's prompt.
  - **Minibatch size 3** per iteration.
  - Pareto selection keeps every candidate that is best on at least one training instance, then samples among them. It beats always-pick-best by about 6.4% aggregate.
  - A system-aware Merge (crossover) is invoked at most 5 times per run. — [arXiv HTML](https://arxiv.org/html/2507.19457v1)
- **Results (aggregate):**

  | Model | Baseline | MIPROv2 | GRPO | GEPA | GEPA+Merge |
  |---|---|---|---|---|---|
  | Qwen3-8B | 48.85 | 55.11 | 51.14 (24,000 rollouts) | **61.28** | 57.62 |
  | GPT-4.1-mini | 52.67 | 59.71 | not reported | 66.97 | **68.69** |

  — [arXiv HTML](https://arxiv.org/html/2507.19457v1)
- **Rollouts to best test score:**
  - HotpotQA 6,438; IFBench 678; HoVer 6,858; PUPA 2,157.
  - "Up to 35× fewer" than GRPO.
  - Most rollouts go to validation on the Pareto set. Rollouts used as learning signal were far fewer (e.g. **79 for IFBench**).
  - The authors suggest smaller or dynamic validation sets.
  - Splits are train 150 / val 300 (PUPA 111/111). — [arXiv HTML](https://arxiv.org/html/2507.19457v1)
- GEPA prompts are up to 9.2× shorter than MIPROv2's.
- **Limitations:**
  - It optimizes instructions only, with no few-shot demos.
  - The paper does not discuss evaluation noise in depth.
  - It includes inference-time search on code (NPUEval: vector utilization 4.25% → 30.52%; also KernelBench). — [arXiv HTML](https://arxiv.org/html/2507.19457v1)

**optimize_anything**
- "optimize_anything: A Universal API for Optimizing any Text Parameter", arXiv 2605.19633, 19 May 2026, CAIS '26. Authors: Agrawal, Khattab, Zaharia, Stoica, Dimakis et al. — [arXiv HTML](https://arxiv.org/html/2605.19633)
- **Inputs:** a seed artifact (or a natural-language objective in seedless mode), and an evaluator returning a score plus "side information" (ASI). ASI can be text, sub-scores or images.
- **Modes:**
  - No dataset → single-task search.
  - Dataset → multi-task search.
  - Dataset plus valset → generalization, producing one artifact for unseen inputs.
- **Efficiency mechanisms:**
  - The proposer sees **2–3 examples per reflection step**.
  - A candidate is evaluated on the full set **only if it improves on the minibatch**.
  - **Content-addressed evaluation caching** avoids repeated rollouts.
  - The evaluator usually dominates cost. — [arXiv HTML](https://arxiv.org/html/2605.19633)
- **Agent and coding results:**
  - Coding-agent skills on the Bleve repo: Haiku 4.5 79.3% → 98.3%, Sonnet 4.5 94.8% → 100%, resolution time −47%. Proposer was Opus 4.6. Skills transferred across models.
  - ARC-AGI agent architecture: 32.5% → 89.5% test from a ~10-line seed for about $144.70 total, of which about $0.70 was reflection.
  - Circle packing: best score in 63 evaluations (~$3.18), vs OpenEvolve's 200 iterations (~$6.85) to a lower score. — [arXiv HTML](https://arxiv.org/html/2605.19633)
- **Noise:** noisy evaluations are not specifically addressed in the part read.

**gskill (GEPA's coding-agent skill learner, blog 18 Feb 2026)**
- SWE-smith generates about 300 tasks per repo, split into train, val and test. optimize_anything evolves the skill files.
- With Mini-SWE-Agent on gpt-5-mini, under 300 rollouts:
  - Jinja resolve rate 55% → 82%.
  - Bleve resolve rate 24% → 93%.
- Some learned skills are specific to SWE-smith-style tasks. — [GEPA blog](https://gepa-ai.github.io/gepa/blog/2026/02/18/automatically-learning-skills-for-coding-agents); [CAIS demo](https://caisconf.org/program/2026/demos/learning-skills-coding-agents/)
- **Self-reported only.** No independent replication was found. SWE-Skills-Bench (arXiv 2603.15401) independently questions whether skills help in real SWE work (UNVERIFIED, not read). — [arXiv](https://arxiv.org/pdf/2603.15401)

### Inferences
- With ~100 tasks and 5–20 minutes per episode, GEPA's default validation-heavy budget (hundreds to thousands of rollouts) is roughly 100–2,000 GPU-hours. A small or subsampled Pareto/validation set is necessary.
- The useful pieces to adopt are the minibatch-of-3 gate, caching, and Pareto-per-instance selection.

### Gaps
- No primary GEPA guidance was found on repeated-seed evaluation or statistical acceptance tests for noisy agent episodes.
- The exact metric-call budget for the ARC-AGI agent run was not stated in the portion read.

## 3. Other methods: DSPy optimizers, ACE, TextGrad, Trace/OptoPrime, AutoPDL, ADAS, DGM, SICA, AlphaEvolve/OpenEvolve

### Takeaway
The methods split into three families:
- **Prompt and demo optimizers** (MIPROv2, BootstrapFewShot, SIMBA, AutoPDL, TextGrad). These are cheap per step but optimize only text or configuration.
- **Context and playbook learners** (ACE). These are online and incremental, with good agent results on AppWorld.
- **Code-level agent designers** (ADAS, DGM, SICA, OpenEvolve, Meta-Harness, AHE). These are the most powerful for coding agents but the most expensive: DGM took about 2 weeks per SWE-bench run.

### Cited Findings
**ACE (Agentic Context Engineering)**
- arXiv 2510.04618, ICLR 2026. — [arXiv](https://arxiv.org/html/2510.04618v1); [MSR](https://www.microsoft.com/en-us/research/publication/agentic-context-engineering-evolving-contexts-for-self-improving-language-models/)
- **What it optimizes:** a growing "playbook" context, built by a Generator → Reflector → Curator loop that makes structured incremental (delta) updates.
- **Context collapse:** the failure where whole-context LLM rewrites shrink accumulated context into uninformative summaries, observed on AppWorld. ACE also names "brevity bias". — [arXiv](https://arxiv.org/html/2510.04618v1)
- **Results:**
  - +10.6% on agent benchmarks and +8.6% on finance.
  - It learns from execution feedback without labels.
  - It matches IBM-CUGA (GPT-4.1, top of the AppWorld leaderboard) on average and beats it on test-challenge, using a smaller open-source model.
  - A figure reports AppWorld 59.5% vs 42.4% base. — [arXiv](https://arxiv.org/html/2510.04618v1)
- **As a baseline elsewhere:**
  - Meta-Harness beats ACE by 7.7 points with 4× fewer tokens. — [Meta-Harness](https://arxiv.org/html/2603.28052v1)
  - AHE reports ACE at 68.9 on TB2, below the 69.7 seed. — [AHE](https://arxiv.org/html/2604.25850v2)

**TextGrad**
- arXiv 2406.07496. It backpropagates LLM-written "textual gradients" through a computation graph.
- **Results:**
  - GPQA with GPT-4o: 51% → 55%.
  - LeetCode-Hard solution optimization: 36% vs 23% for gpt-4o zero-shot and 31% with Reflexion (5 seeds), about a 20% relative gain.
  - This is mostly instance-level, test-time optimization, not harness learning. — [arXiv](https://arxiv.org/html/2406.07496v1)

**Trace / OptoPrime**
- arXiv 2406.16218. Trace records the workflow's execution trace as a graph using PyTorch-like syntax. OptoPrime is an LLM optimizer that updates arbitrary parameters, including code, prompts and hyperparameters.
- The authors say it is "often competitive with specialized optimizers".
- No coding-agent benchmark numbers were found. — [arXiv](https://arxiv.org/html/2406.16218)

**AutoPDL**
- AutoML 2025 (PMLR 293). It runs a **successive-halving** search over agentic and non-agentic prompting patterns (e.g. ReAct, ReWOO) and demonstrations, and outputs readable PDL programs.
- Evaluated on 3 tasks and 6 LLMs (8B–70B), with gains up to 68.9 pp.
- v2 reports an average of 9.06 ± 15.3 pp, so the figures differ by version. — [PMLR](https://proceedings.mlr.press/v293/spiess25a.html); [arXiv](https://arxiv.org/abs/2504.04365v2)

**DSPy optimizers**
- MIPROv2 does Bayesian search over instructions and demos.
  - It is beaten by GEPA (55.11 vs 61.28 on Qwen3-8B; 59.71 vs 66.97 on GPT-4.1-mini). — [GEPA](https://arxiv.org/html/2507.19457v1)
  - The description of MIPROv2 comes from a secondary source. — [morphllm guide](https://www.morphllm.com/prompt-optimization)
- **SIMBA and BootstrapFewShot:** no primary benchmark numbers were found (see Gaps).

**ADAS / Meta Agent Search**
- Hu, Lu, Clune, arXiv 2408.08435, ICLR 2025. A meta agent writes new agents as code, building on an ever-growing archive of discoveries.
- DROP F1 +13.6 points. The MGSM gain was cut off in the snippet. — [arXiv](https://arxiv.org/abs/2408.08435)

**Darwin Gödel Machine (DGM)**
- arXiv 2505.22954. It modifies its own Python agent code: tools (e.g. finer-grained edit and view) and workflow (multiple attempts, an FM selecting among solutions). The outer archive and parent-selection loop are fixed. — [arXiv HTML](https://arxiv.org/html/2505.22954v3)
- **Budget:**
  - 80 iterations (2 parallel for SWE-bench).
  - **Staged evaluation:** 10 tasks, then +50 (60 total). If the agent scores >40% and is in the archive's top 2, it gets +140 (200 total).
  - Parent selection weights performance and favors parents with fewer children.
  - Self-modifier: Claude 3.5 Sonnet.
  - About **2 weeks per SWE-bench run** with "significant API costs". — [arXiv HTML](https://arxiv.org/html/2505.22954v3)
  - About $22K per run according to the HF summary — **UNVERIFIED** in the arXiv text. — [HF](https://huggingface.co/papers/2505.22954)
- **Results:**
  - SWE-bench 20.0 → **50.0**; Polyglot 14.2 → 30.7.
  - Model transfer: Claude 3.7 19.0 → 59.5; o3-mini 23.0 → 33.0.
  - Cross-benchmark transfer: SWE-bench-evolved agent on Polyglot 28.9.
  - Ablations without self-improvement or without open-ended exploration plateau. The HF summary cites 39.0% for the no-self-improvement variant (UNVERIFIED). — [arXiv HTML](https://arxiv.org/html/2505.22954v3); [HF](https://huggingface.co/papers/2505.22954)

**SICA (Self-Improving Coding Agent)**
- arXiv 2504.15228. The agent edits its own codebase.
- Random subset of SWE-bench Verified: 17% → 53%. Its utility function weighs cost and speed alongside benchmark performance. — [arXiv](https://arxiv.org/pdf/2504.15228v1)

**AlphaEvolve / OpenEvolve**
- In Meta-Harness's harness search, OpenEvolve reached median 39.1 / best 43.3 vs Meta-Harness 50.0 / 56.7. It needed about 10× more evaluations to reach Meta-Harness's early level. — [Meta-Harness](https://arxiv.org/html/2603.28052v1)
- In optimize_anything's circle-packing comparison, OpenEvolve needed 200 iterations (~$6.85) to reach a lower score than optimize_anything's 63 evaluations. — [optimize_anything](https://arxiv.org/html/2605.19633)

### Inferences
- For coding-agent harnesses, the methods with real coding-benchmark evidence are DGM, SICA, Meta-Harness, AHE and gskill/optimize_anything. Prompt-only optimizers have little direct SWE-bench or TB evidence. AHE's ablation suggests prompt-only edits can even hurt.

### Gaps
- No primary-source numbers were obtained for SIMBA, BootstrapFewShot on agent tasks, Trace on coding agents, or the ADAS MGSM gain.
- No primary AlphaEvolve paper result on agent scaffolds was found.
- The DGM dollar cost and ablation scores (Appendix A.1, E.1) were not read.

## 4. Best fit for 5–20 minutes of GPU time per episode and about 100 training tasks

### Takeaway
A **Meta-Harness/AHE-style coding-agent proposer over a filesystem of raw trajectories** fits best. Gate it with **GEPA-style minibatch acceptance plus DGM-style staged evaluation**, and use AHE-style predicted-fix/regression manifests with rollback. Population and RL-style methods (GEPA defaults, OpenEvolve, full DGM) spend far more evaluations than this budget allows.

### Cited Findings
- Meta-Harness matches the next-best optimizer's final accuracy after about 4 evaluations. Typical runs use about 40–110 candidates. — [arXiv HTML](https://arxiv.org/html/2603.28052v1)
- Raw traces are worth about +15 median points over scores plus code. — [arXiv HTML](https://arxiv.org/html/2603.28052v1)
- AHE: 10 iterations × 89 tasks × k=2 rollouts ≈ 1,780 episodes in about 32 h. That reached +7.3 pp on TB2 and transferred to other models. — [arXiv HTML](https://arxiv.org/html/2604.25850v2)
- GEPA needs 678–6,858 rollouts per benchmark, mostly on validation. Learning-signal rollouts can be under 100. — [arXiv HTML](https://arxiv.org/html/2507.19457v1)
- optimize_anything does a minibatch of 2–3, full evaluation only after a minibatch win, and caching. — [arXiv HTML](https://arxiv.org/html/2605.19633)
- DGM's staged 10 → 60 → 200 task evaluation, run for 80 iterations, still took about 2 weeks. — [arXiv HTML](https://arxiv.org/html/2505.22954v3)
- gskill got large gains with fewer than 300 rollouts on about 300 synthetic tasks per repo. — [GEPA blog](https://gepa-ai.github.io/gepa/blog/2026/02/18/automatically-learning-skills-for-coding-agents)

### Inferences
- **Arithmetic:** at 10 minutes per episode, 100 tasks is about 17 GPU-hours per full evaluation. A k=2 evaluation is about 33 GPU-hours.
  - A 20-candidate Meta-Harness-style run with full evaluation of every candidate is about 330–670 GPU-hours. This is feasible only across parallel GPUs, or with staged evaluation (e.g. 10–20 task screens, full 100 only for promising candidates).
- **Noise:** with 100 tasks, one rollout per task has a standard error of about 5 pp at 50% pass rate. Gains under about 5–7 pp (e.g. Meta-Harness's +1.7 pp TB2 margin) are not resolvable without repeated rollouts or paired per-task comparisons.
  - Use a fixed held-out split, e.g. 70 search / 30 held-out. Both published TB2 results did not hold out.
- **Feedback:** keep full raw trajectories, the per-task pass/fail matrix and harness diffs on disk for the proposer. Do not feed only summaries.
- **What to edit:** prioritize structural edits (tools, middleware, context or environment bootstrap, memory) over prompt prose.
- **Supplement:** synthetic SWE-smith-style tasks (as in gskill) can enlarge the search set cheaply when episodes are short.
- **Hygiene:** keep the reference fix and verifier read-only to the proposer, as AHE does.

### Gaps
- No paper directly studies harness optimization under about 100 tasks with 5–20 minute GPU episodes and small open models.
- Meta-Harness and AHE both used frontier API models. Transfer of the method to a locally served small model is unverified.
- No published statistical acceptance protocol (paired tests, repeated seeds) was found for harness search on noisy coding benchmarks.
