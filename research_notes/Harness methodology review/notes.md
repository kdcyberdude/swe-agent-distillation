# Harness methodology review (2026-11-24)

Scope: is our Inkling-2-Mini ADK harness-improvement loop proven practice, and what to change for much higher solve rates faster. Builds on `reports/Agent harness optimization methods.md` and its notes; that material (Meta-Harness raw-trace ablation, AHE component ablation, GEPA/ACE, SWE-agent ACI ablations, SWE-smith repetition, Complexity Trap, R2E-Gym verifier scaling, temperature, McNemar/racing arithmetic) is not repeated here except as a pointer.

Evidence labels: **[source]** read in this session; **[code]** verified in the pinned organizer wheels; **[inference]** our reasoning; **[unverified]** snippet or memory only.

---

## Q1. Which scaffolds report the biggest gains for small models, and why

### Takeaway
For small/open models, the scaffolds with the largest gains **constrain the horizon of each phase and hand off explicit text artifacts between phases**. They also **sample several hypotheses or patches and select among them by execution**. Free-form ReAct loops fail on small models mainly through loops, empty patches and long unproductive runs. Pipeline failures concentrate in localization. So a pipeline needs either a better localizer or several diverse localizations. Most headline pipeline numbers also rely on fine-tuning and 40–400 candidates per issue. That budget is far beyond one 200-call episode, so the transferable part is the *structure*, not the absolute number.

### Cited findings

**Specialized workflow vs free-form loop, same small models, zero-shot** — SWE-Gym, [arXiv 2412.21139](https://arxiv.org/pdf/2412.21139) **[source]**

| Qwen2.5-Coder | OpenHands (free-form CodeAct) | MoatlessTools (fixed workflow) |
|---|---|---|
| 7B, Lite | 1.0% | **7.0%** |
| 32B, Lite | 3.0% | **19.0%** |

- The authors' explanation is that MoatlessTools "constrains the language model's action space to pre-defined specialized workflows, reducing task horizons".
- OpenHands zero-shot failure signature on Verified:
  - stuck-in-loop (same action three times): 39.6% for 7B and 29.4% for 32B;
  - empty patch: 45.8% for 7B.
- Fine-tuning on 491 trajectories lifted OpenHands to 10.0/12.7/15.3% on Lite (7B/14B/32B). That still trails zero-shot Moatless 32B.
- This is the most direct small-model evidence that a structured workflow beats a free loop. It is a 2024 comparison on weaker models than Inkling.

**Fixed localize → repair → validate pipelines** (Verified unless noted)
- **Co-PatcheR**, 3 × Qwen2.5-Coder-14B (NeurIPS 2025), [arXiv 2505.18955](https://arxiv.org/html/2505.18955v2) **[source]**
  - Resolved: **46.0%** in the PatchPilot scaffold and 45.2% in Agentless-mini.
  - Structure:
    1. file-level then line-level localization;
    2. generation with self-critique;
    3. two validator models write issue-reproducing PoC tests, with and without assertions;
    4. functionality tests and a majority vote pick the patch.
  - Budget per issue: 5 root causes, 60 candidate patches, 4 PoCs.
  - Reasoning length: no reasoning 40.6%, 2K tokens 43.8%, 8K tokens 44.2%.
  - The 32B model gained "not significantly" over 14B. More localization samples flatten out, and too many patch candidates hurt validation.
  - Comparison rows:
    - SWE-RL-70B (Agentless-mini, 400 candidates): 41.0%.
    - SWE-Fixer (BM25 + 7B retriever + 72B editor, 2 model calls): 32.8%.
- **Kimi-Dev-72B**, [arXiv 2509.23045](https://arxiv.org/abs/2509.23045v3) **[source]**
  - The Agentless workflow scores **60.4%**.
  - The same lineage as a SWE-Agent, after 5k-trajectory SFT, scores 48.6% pass@1.
  - So for the same weights, the workflow beat the agent by about 12 pp. The authors note that agentic adaptation is brittle without an Agentless-style skill prior.
- **SWE-Fixer** gives 30.2–32.8% from two model calls, [arXiv 2501.05040](https://arxiv.org/html/2501.05040v3) **[source]**.

**Pipeline vs agent failure modes** — [arXiv 2509.13941](https://arxiv.org/html/2509.13941v1) **[source]**. All three tools ran on Claude 3.5 Sonnet.
- Resolved: OpenHands 53.0%, Agentless 50.8%, Tools+Claude 49.0%. Each solved 30–60 unique issues, so the tools are complementary (portfolio).
- Failures by architecture:
  - Agentless: 51.3% of failed issues contain a **localization** error.
  - Agentic tools: about 50% contain **Iteration & Validation** errors.
- Flawed-reasoning failures take about 3.5× the steps of successes. OpenHands needs 54 rounds to cover 80% of its failures, compared with about 25 rounds to cover 80% of its successes.
- Oversight helps. An Expert–Executor design recovered 24 of 108 OpenHands failures (22.2%).

**Small MoE / small dense models: scaffold and coverage**
- **Qwen3-Coder-30B-A3B** (the closest analogue to a small MoE)
  - OpenHands v0.54: 51.9 ± 0.2 on 484 Verified tasks ([Nebius](https://nebius.com/blog/posts/openhands-trajectories-with-qwen3-coder-480b)) **[source: snippet]**.
  - Bash-only mini-swe-agent: **33.2 pass@1 but 67.4 pass@100** ([mini-coder](https://rdolmedo.github.io/blogs/minicoder.html)) **[source]**.
  - "Termination Lag" ([arXiv 2611.14960](https://arxiv.org/abs/2611.14960)) reports OpenHands 43.8 vs mini-SWE-agent 32.4 for Qwen3-Coder **[source: search snippet]**.
  - So a richer tool scaffold beat bash-only by about 10–19 pp for this model. Coverage is about twice pass@1, which means selection, not capability, is the binding constraint.
- **mini-coder-4b**: 26.8 pass@1 and 60.2 pass@100. Qwen3-4B-Instruct: 4.0 / 25.1 ([mini-coder](https://rdolmedo.github.io/blogs/minicoder.html)) **[source]**.
- **Devstral Small** (24B, OpenHands): 46.8% for 1.0, 53.6% for 1.1. The gain came from training, and the protocol allowed up to 3 attempts ([Devstral](https://arxiv.org/html/2509.25193v1)) **[source: snippet]**.

**Search / tree methods**
- **SWE-Search** (Moatless + MCTS + value function): a 23% relative gain across 5 models, including Qwen2.5-72B, Llama-3.1-70B and DeepSeek-V2.5 ([arXiv 2410.20285](https://arxiv.org/pdf/2410.20285)) **[source: snippet; per-model rows not read]**.
- **LocAgent** (code-graph localization): fine-tuned Qwen2.5-Coder-32B is comparable to Claude-3.5 at about 86% lower cost, with +12% downstream Pass@10 ([arXiv 2503.09089](https://arxiv.org/abs/2503.09089v2)) **[source: abstract]**.
- **AFlow** (MCTS over workflow code): "smaller models outperform GPT-4o on specific tasks at 4.55% of its inference cost" ([arXiv 2410.10762](https://arxiv.org/abs/2410.10762)) **[source: abstract]**.

**Late-trajectory loss (why to checkpoint)**
- **Coherence Collapse** ([arXiv 2603.24631](https://arxiv.org/abs/2603.24631)) **[source: abstract]**
  - 60–69% of SWE-Agent/OpenHands failures *reach and edit the correct functions* but still produce a wrong patch.
  - In 5 cases a patch bit-identical to gold was produced and then destroyed. An edit-commit checkpoint recovered all 5.
  - A consensus variant gave +3.0 pp on GPT-5 (p = 0.08).
- **Termination Lag** ([arXiv 2611.14960](https://arxiv.org/abs/2611.14960)) **[source: abstract]**
  - In 38–82% of successful runs, the first source edit was already correct.
  - In 1–8% of runs, later work undid a correct patch.

**Memory and notes that survive truncation**
- **Confucius Code Agent** ([arXiv 2512.10398v6](https://arxiv.org/html/2512.10398v6)) **[source]**
  - Context management (an architect summary of goals, decisions, TODOs and error traces, plus file-based `analysis.md`/`todo.md` memory) on SWE-Bench-Pro-100:
    - Claude 4 Sonnet: 42.0 → **48.6 (+6.6)**;
    - Claude 4.5 Sonnet: +0.6 only.
  - Cross-run notes: +1.4 pp and −11k tokens.
  - Read: memory/compaction design matters more for weaker models. All tested models are closed.
- **Context-Folding** (branch → sub-trajectory → return summary; [arXiv 2510.11967](https://arxiv.org/abs/2510.11967v1)) **[source: abstract]**: matches ReAct baselines with up to **10× smaller active context** on deep-research and SWE tasks. The gain relies on FoldGRPO RL training.
- **ACON** ([arXiv 2510.00615](https://arxiv.org/html/2510.00615v3)) **[source: abstract/summary]**
  - Optimizes the *natural-language compression guideline* from paired trajectories where full context succeeds and compressed context fails.
  - Distilled to small LMs, it gives up to 46% improvement (AppWorld/OfficeBench, not SWE).
- **SWE-Exp, ExpeRepair, MemGovern** (cross-task experience banks): +4.65% average for MemGovern. These show gains only on frontier/DeepSeek models **[source: snippets]**. Low priority for us, and they risk task leakage.

### Structural features that drove the gains
1. **Bounded per-phase horizon and a constrained action space.** Seen in Moatless and Agentless/Co-PatcheR. Each phase has one job and stops, which directly suppresses read-loops.
2. **Explicit text artifacts between phases.** A localization list, root cause or PoC test is passed forward as text, not left in an ever-growing context.
3. **Multiple hypotheses or candidates plus execution-based selection.** Co-PatcheR: 5 root causes and 60 patches. R2E-Gym's hybrid verifier reaches 51 vs 34.4 (prior report). The pass@k ≫ pass@1 gaps quantify the headroom.
4. **Reproduction (PoC) tests as the selector.** Agentless, Co-PatcheR (removing the PoC hurts), Expert–Executor oversight.
5. **Structure-aware search for localization.** LocAgent graph tools; SWE-agent's summarized-search +6 pp (prior report).
6. **Checkpointing the best patch.** Coherence Collapse and Termination Lag.

---

## Q2. What our declarative surface can express (verified against the pinned wheels)

Sources inspected:
- `adk_submission-0.2.13`: `schema.py`, `builders/*.py`, `resolvers/tools.py`, `resolvers/callbacks.py`, `limits.py`;
- `swegemma-0.2.11`: `harness/agent_runner.py`, `tools/__init__.py`;
- `google_adk-1.36.1`: `tools/agent_tool.py`, `flows/llm_flows/contents.py`, `flows/llm_flows/compaction.py`, `utils/instructions_utils.py`, `runners.py`, `agents/llm_agent.py`;
- `data/HARNESS_README.md` §2, §5, §7.2, §10.

The wheels are in `/alex/gemma_swe_artifacts/competition_contract_audit_20261108/current-wheels/`.

### Mechanics that matter **[code]**

- **LlmAgent fields:** `instruction`, `output_key`, `include_contents: default|none`, `tools` (names or `agent_tool: {config_path, skip_summarization}`), `skills`, `sub_agents`, `generate_content_config`, `disallow_transfer_*`. Workflow agents: `SequentialAgent`, `ParallelAgent`, `LoopAgent(max_iterations ≤ 500)`. Nesting is allowed up to depth 50.
- **Callbacks are inert.** The host calls `compile_submission` without a `CallbackRegistry`, and `resolve_callback_fields` returns `{}` when the registry is None. Callback names in YAML are silently ignored.
- **No `exit_loop` tool in the registry.** A LoopAgent ends only at `max_iterations` or when the episode ends. The harness breaks its event loop on the first final text response after `submit_patch` (`agent_runner.py`), so **`submit_patch` followed by a short final text is the loop exit**.
- **More host tools exist than our five.** The registry has `run_command`, `read_file`, `write_file`, `edit_file`, `submit_patch`, **`get_status` (free)** and **`search_similar_code`, `get_code_neighbors`, `get_code_subgraph`**. The graph tools use precomputed per-repo graph/embedding files; local `data/graphs/` has 256. The prompt section "Code Intelligence Tools" is appended *only if* they are declared and the repo's data exists (HARNESS_README §5.2 item 6). Whether the hidden eval repos ship graph data is **unknown**. The prompt must keep a grep fallback.
- **State templating.**
  - `{problem_description}` and `{hints?}` are in session state from the start. Any `output_key` value becomes `{key}`.
  - The instruction is re-rendered from state on *every* model call and is never compacted. **State is the only memory the compactor cannot touch.**
  - A missing non-optional key raises `KeyError`. Use `{key?}` for anything that may not exist yet.
  - Gotcha: the regex `{+[^{}]*}+` matches *any* brace-wrapped valid identifier in an instruction, and doubled braces do not escape it. A code example like `f"{name}"` in a prompt would crash the episode unless `name` is in state. Skills are not templated: they load via tool.
- **`output_key`** stores only the agent's **final non-thought text** (`__maybe_save_output_to_state`). The final message must therefore *be* the report.
- **`include_contents: none`.** The agent sees only events since the last user message or another agent's reply. In a SequentialAgent, a later stage sees "For context: [prev_agent] said: …" plus its own calls, and *not* the earlier stages' tool outputs. It also does not see the host task prompt, so it needs `{problem_description}` in its instruction.
- **Compaction** (token threshold) runs as a request processor before each model call, on the shared session. Short `include_contents: none` stages rarely reach 14.3k, so they are effectively compaction-proof. Edge case to check in traces: a compaction event that subsumes the previous stage's reply could shift the current-turn boundary.
- **AgentTool caveat.**
  - The child runs in a **new Runner/InMemorySession with no `events_compaction_config`**, so nothing is compacted inside the child. A child that reads 6–8 large files can overflow 32k (prompt ≤ 32768 − 8192). An overflow error would surface to the parent as a tool error, and the child's work would be lost.
  - Parent state is copied in. The child's `state_delta`, including its `output_key`, is forwarded back to the parent.
  - The child's tool calls count against the 200-call budget because the tools are context-bound. Its LLM calls are not in the parent session's turn count.
  - **Net:** use AgentTool only for short, bounded lookups. Use SequentialAgent stages for real localization.
- **The harness nudge acts as a free outer loop.** If the root finishes without `submit_patch`, the harness sends "Please continue…" and calls `runner.run_async` again. Sequential and Loop agents are not "transferable", so `_find_agent_to_run` returns the **root, and the pipeline restarts at stage 1**. The stop condition is 3 consecutive nudges *with no tool call*. Stage 1 should therefore read `{review?}` so that a restart re-localizes with knowledge of the failed attempt.
- **ParallelAgent shares one sandbox and `/workspace`.** Only read-only branches are safe in parallel. File tools are confined to `/workspace` (`_resolve_workspace_path`). Scratch artifacts such as repros, saved patches and notes go in `/tmp` via `run_command`.
- **Per-agent `generate_content_config`.** Stages can differ, for example a higher temperature for diverse localizers. `max_output_tokens` must stay at 8192 (README: vLLM context rejection).

### Recommended pipeline (top structural candidate) **[inference; built from verified mechanics]**

```
agent.yaml                      # root
agent_class: SequentialAgent
name: swe_pipeline
sub_agents:
  - config_path: stages/localize.yaml
  - config_path: stages/reproduce.yaml
  - config_path: stages/repair_loop.yaml
  - config_path: stages/finalize.yaml
```

```
stages/localize.yaml            # read-only, sees host task prompt + workspace tree
name: localize
model: <inkling alias>
include_contents: default
tools: [run_command, read_file, get_status, search_similar_code, get_code_neighbors]
output_key: loc
generate_content_config: {temperature: 1.0, max_output_tokens: 8192}
instruction: |
  You only LOCALIZE; you cannot edit. Use at most ~20 tool calls (get_status is free).
  Prior failed attempt (may be empty): {review?}
  Never re-read a range you already read. After every 4 calls write one line
  "LEDGER: <file:lines> -> <finding>" in your own text.
  Finish with ONLY this report (it is the only thing later stages see):
  FILES: <path:start-end — why>  (≤4)
  ROOT_CAUSE_1 / ROOT_CAUSE_2: <hypothesis + quoted evidence line>
  REPRO_IDEA: <one command/snippet that should fail now>
  EDIT_PLAN: <function(s) + minimal change>
```

```
stages/reproduce.yaml
name: reproduce
include_contents: none
tools: [run_command, read_file]
output_key: repro
instruction: |
  Issue: {problem_description}
  Localization: {loc}
  Write /tmp/repro.py (never inside /workspace), run it, confirm it FAILS on current code.
  Final reply only: REPRO_CMD / OBSERVED (≤15 lines) / REPRODUCES: yes|no
```

```
stages/repair_loop.yaml
agent_class: LoopAgent
name: repair_loop
max_iterations: 3
sub_agents:
  - config_path: fix.yaml
  - config_path: verify.yaml

stages/fix.yaml
name: fix
include_contents: none
tools: [read_file, edit_file, run_command]
output_key: attempt
instruction: |
  Issue: {problem_description}
  Localization: {loc}
  Reproduction: {repro?}
  Last review (empty on first try): {review?}
  Make the smallest source edit that addresses ROOT_CAUSE (switch to ROOT_CAUSE_2 if the
  review rejected #1). After each edit run `python -m py_compile <file>`, then REPRO_CMD.
  Final reply only: CHANGED: <file:func> / WHY / REPRO_RESULT

stages/verify.yaml
name: verify
include_contents: none
tools: [run_command, read_file, submit_patch]
output_key: review
instruction: |
  Issue: {problem_description}   Attempt: {attempt}   Repro: {repro?}
  Run `git -C /workspace diff`, REPRO_CMD, and the nearest existing tests (pytest -x -q <tests near FILES>).
  If repro passes and no new failures: `git -C /workspace diff > /tmp/best.patch`,
  delete scratch files in /workspace, call submit_patch, reply "DONE".
  Otherwise reply only: VERDICT: FAIL / EVIDENCE (≤15 lines) / NEXT: <what fix should change>
```

```
stages/finalize.yaml            # reached only if 3 loop iterations never passed
name: finalize
include_contents: none
tools: [run_command, submit_patch]
instruction: |
  If /tmp/best.patch exists, restore it (git checkout . && git apply /tmp/best.patch);
  otherwise keep the current diff if it compiles. Remove scratch files, call submit_patch, reply "DONE".
```

Arms to test after the base pipeline works:
- **(B) Diverse localization.** Replace `localize` with a `ParallelAgent` of 2 read-only localizers with different entry strategies: one traceback/symptom-first, one API/symbol-first using the graph tools. They write `loc_a` and `loc_b`, and a short `merge` stage (`include_contents: none`) writes `loc`. This is the Co-PatcheR "multiple root causes" analogue. It costs about 1.5–2× localization calls.
- **(C) Round-based localization.** Use it if `localize` itself still loops: a `LoopAgent(max_iterations: 3)` of a short explorer with `include_contents: none` that rewrites `{loc_notes?}` each round.
- **(D) Best-patch checkpoint inside `fix`.** Save `/tmp/best.patch` whenever the repro passes, even before full verification.

Measure per stage: tool calls, compaction count, `REPRODUCES` rate, and loop iterations used. The success criterion for "no-edit" failures is that zero episodes end with an empty diff.

---

## Q3. Is our evaluation and search sound?

### Problems with the current loop

1. **One-pass failure-first racing is biased by regression to the mean.** A task the incumbent failed once with true pass rate *p* is "fixed" by an *identical* candidate with probability *p*.
   - The null expectation for the number of fixes on a failing set *F* is Σ_{i∈F} p_i. Likewise, the expected regressions on the solved set *S* are Σ_{i∈S}(1−p_i).
   - At about 60% pass@1, many failing tasks have *p* in the range 0.2–0.6, so several "fixes" per candidate are expected from noise alone **[inference]**.
   - Any candidate screened this way and accepted without same-batch incumbent reruns, or without comparison to the archive-based null, carries a winner's-curse premium. The prior report's p ≈ 0.125 example is the same issue.
2. **The never-solved tasks are not informative at one pass.** If each of the 15 has p = 0.05, P(≥ 2 solved in one pass) = 17%. At p = 0.10 it is 45% **[inference: binomial]**. "The best harness solves 2/15" is therefore consistent with no improvement. Estimate their incumbent pass@k first, with k ≈ 4. Tasks still at 0/k are probably beyond harness reach and should not drive search.
3. **Overfitting the 92-task pool through three channels.**
   - Opus sees raw traces of the same tasks it is scored on.
   - Frontier solves of *the same tasks* are distilled into procedures, which leaks task-specific solution knowledge even after repo names are stripped.
   - Many candidates are compared on one fixed pool (multiple comparisons).

   The no-repo-name guard does not address any of these. Evidence that small pools mislead:
   - a 24-example dev set could not separate configurations that differed by 8.34 pts on a 120-example held-out set ([arXiv 2608.00243](https://arxiv.org/pdf/2608.00243)) **[source: snippet]**;
   - GEPA with 30 training examples overfit to 34.0% vs a 62.4% seed ([MAGE, arXiv 2607.11944](https://arxiv.org/pdf/2607.11944)) **[source: snippet]**;
   - OPRO saw 5–20% train–test gaps ([arXiv 2309.03409](https://arxiv.org/pdf/2309.03409)) **[source: snippet]**;
   - Microsoft's agent-optimizer lessons used 91–200-item validation sets and warn that "small sets are noisy, and a gain on them is hard to trust" ([blog](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/six-lessons-for-reliable-agent-optimizer-gains-on-harder-agents/4551357)) **[source]**.
4. **Frontier procedures are mismatched to the small model.** Sonnet/Opus procedures assume reliable long-context memory that Inkling under 14.3k compaction lacks. The model's *own* success-vs-failure pairs on the same task are a better contrast (SWE-Gym/SWE-smith use the policy's own or teacher trajectories, capped per instance). ACON's paired *full-context-success vs compressed-failure* is the closest published method for our bottleneck.
5. **The search space is weighted toward prose overlays.** AHE found prompt-only edits cost −2.3 pp (prior report). Microsoft's lesson 6: "Optimization refines a working system. It does not rescue a broken one." Our main failure is architectural: findings lost to compaction.

### What the harness-search literature does that we are missing
- **Held-out test separate from search.**
  - ADAS and AFlow search on a validation split and report on a separate test split. AFlow's split is about 1:4 **[unverified: memory]**.
  - Meta-Harness and AHE did *not* separate them, and both list this as a limitation (prior report).
  - Our hidden eval uses unseen repos, so **hold out whole repos**, not random tasks.
- **Predicted-fix manifests, scored empirically** (AHE): fix precision 33.7% and regression precision 11.8%. We have manifests, but regressions must be measured, never trusted (prior report).
- **Parent selection by lineage, not by the single best score.** HGM's clade metaproductivity beats DGM/SICA with 2.38× fewer CPU-hours ([HGM](https://arxiv.org/abs/2510.21614v3)) **[source: snippet]**. GEPA uses a Pareto per-task frontier. Practical version for us: keep 3–4 structurally different parents alive, and do not tune overlays on top of one incumbent.
- **A reusable holdout discipline.** Classical "Thresholdout" / adaptive data analysis (Dwork et al., 2015) **[unverified: memory]**. Query the holdout only for finalists, a fixed small number of times.
- **Fix the system before optimizing text** (Microsoft lesson 6; AHE: structure > prompt).

### Concrete protocol **[inference]**
1. From the archive, compute per-task p̂ (k ≥ 3) for the incumbent. Split the 92 tasks into:
   - **discriminative** (0.15 ≤ p̂ ≤ 0.85), which form the screening pool;
   - **solid** (p̂ > 0.85), which form a cheap regression canary at k = 1;
   - **out-of-reach** (0/k), which are skipped.
2. Hold out about 25% of tasks **by repo**. Never show their traces or frontier solves to Opus. Evaluate them only for finalists, k = 2.
3. Screen each candidate on the discriminative pool at k = 2, together with the incumbent in the same batch, or against archive p̂ when serving is frozen. Report candidate fixes minus Σp̂, and McNemar on per-task majority outcomes. Drop clear losers after half the pool (racing).
4. For structural arms (pipeline vs single agent), report secondary diagnostics: empty-diff rate, stage tool-call distribution, and repro rate. These explain *why* a result moved, and they move with fewer samples than solve rate does.

---

## Q4. Top 5 changes ranked by expected solve-rate gain per GPU-hour

| # | Change | Why (evidence) | GPU cost |
|---|---|---|---|
| 1 | **Stage-isolated pipeline with state handoff**: `localize`(read-only, `output_key: loc`) → `reproduce` → `LoopAgent(fix → verify)`, later stages `include_contents: none` and fed `{problem_description}`, `{loc}`, `{repro}`, `{review?}` | Targets the dominant failure, endless reading with findings wiped by compaction, because state is never compacted. Fixed workflows beat free loops for small models (SWE-Gym: 7 vs 1% at 7B, 19 vs 3% at 32B). Workflow > agent for the same weights (Kimi-Dev: 60.4 vs 48.6). 14B pipeline 46% (Co-PatcheR). Our planner→fixer already guarantees an edit, and the loop plus `{review?}` addresses "plan often wrong". | 1 screen on the discriminative pool at k = 2 plus a paired confirmation |
| 2 | **Fix the evaluation before more search**: null-expected fixes (Σp̂), same-batch incumbent, discriminative pool k = 2, repo-held-out finalists, out-of-reach tasks dropped | Failure-first one-pass screening rewards regression to the mean. 2/15 never-solved is 17–45% likely under no change. Small dev sets mislead by about 8 pts ([2608.00243]). | about 0 GPU; saves an estimated 30–50% of screening runs |
| 3 | **In-episode verify, retry and checkpoint**: PoC repro as the selector, `/tmp/best.patch` saved on the first pass, restored at finalize, `{review}` feedback driving a second hypothesis | Coverage ≫ pass@1 for small models: Qwen3-Coder-30B-A3B 33.2 → 67.4 pass@100, DeepSWE 34.4 → 52.9 pass@5. PoC validation is central to Co-PatcheR. 1–8% of runs destroy a correct patch (Termination Lag), and a checkpoint recovered 5/5 gold-identical losses (Coherence Collapse). | an ablation arm of #1 |
| 4 | **Declare `search_similar_code`, `get_code_neighbors` and `get_status` in `localize`**, with a grep fallback | Host-provided structure-aware localization. The prompt section is auto-appended only when the tools are declared. Graph localization is near-frontier for a 32B model (LocAgent). Summarized search +6 pp (SWE-agent). Risk: hidden eval may lack graph data, so first check whether the organizer ships it for eval repos. | 1 paired arm on the discriminative pool |
| 5 | **ACON-style ledger design**: replay tasks at a 24k vs 14.3k compaction trigger (local runner flags exist). Tasks that pass at 24k but fail at 14.3k identify which facts must be restated in agent text or state. Bake those fields into the stage reports and `LEDGER` lines. | Compaction is the stated root cause. ACON gains up to 46% for small LMs (non-SWE). CCA context management +6.6 pp on the weaker Claude. | about 1 run of the discriminative pool per arm; diagnostic |

Deprioritize:
- more Opus prose overlays on a single incumbent;
- procedures distilled from frontier solves of the *same* tasks (leakage and capability mismatch);
- screening dominated by never-solved tasks;
- an AgentTool localizer (no compaction inside the child, so a 32k overflow risk);
- cross-task experience banks (no small-model evidence, leakage risk).

---

## Gaps / caveats
- No paper measures ADK Sequential/Loop/output_key pipelines for a small model. Item 1's size is an extrapolation from Moatless/Agentless-style results, which used fine-tuned models and many more candidates than one 200-call episode allows.
- The SWE-Gym scaffold comparison is from 2024 (Qwen2.5-Coder). Inkling may already handle free loops better; our own ~60% shows it is much stronger.
- Per-model SWE-Search rows, the exact AFlow split, the ADAS held-out numbers and the Thresholdout details were not re-read (**[unverified]**).
- Not checked: whether hidden-eval repos have graph/embedding data. The trace effect of compaction events on the `include_contents: none` current-turn boundary was not tested empirically.
- The per-task p̂ distribution for the 92-task pool was not computed here. The archive used by the harness search is the place to compute it, and it decides how much of the past "fixes" signal was noise.
