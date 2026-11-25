# Kaggle insights: gemma-4-developer-agent (snapshot 2026-11-26)

Read-only research. Nothing was submitted, pushed or modified on Kaggle. Sources are
public notebooks (pulled with `kaggle kernels pull -m`, never executed), the public
leaderboard CSV, and forum threads read through `kaggle competitions topics show`
(the CLI exposes full thread bodies and comments, so the forum **was** readable).
Raw material: `/alex/gemma_swe_artifacts/kaggle_submission_20261126/{notebooks,forum,leaderboard}/`.

Labels: **[host]** = statement by a competition host (Ryan Holbrook, Ashley Oldacre,
Dustin, Elan Markowitz). **[code]** = read in the official wheel installed locally
(`adk_submission 0.2.13`, `swegemma 0.2.11`). **[participant]** = one participant's
report, unverified. **[inferred]** = our deduction.

Thread URLs are `https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/<id>`;
notebook URLs are `https://www.kaggle.com/code/<ref>`.

---

## 0. Leaderboard state

- 6,738 teams. Deadline **2026-12-02 23:59 UTC**. Prize $75k. Small-model bonus prize
  $10k for the best E2B/E4B submission, which must be one of the team's two selected
  finals [host, 751104].
- Public top is **0.24** (18 teams tied; 147 at 0.22, 670 at 0.20, 1,307 at 0.18).
  Scores are floor(k/58) → the **public split is 58 tasks**; 0.24 = 14/58 [743506, and
  our own check on the CSV histogram]. The ~120 hidden tasks split roughly in half.
- A 0.29 existed and was removed: "We fixed a bug in the metric that was allowing some
  agents to achieve improperly high scores" [host, 760126]. Do not try to exploit grading.
- Every public 0.20–0.24 bundle is **31B**. The public E4B results are 0.05–0.08
  (3–5/58) [participant, dheerajpiduru notebook; g4-e4b-v3b says the best public E4B
  config scored 0.08]. The official small-model LB notebook was last updated
  2026-10-20 (top 0.06), so the current small-track standings are **unknown**.
- Noise dominates. Byte-identical bundles: 0.24 / 0.17 / no score; 0.20 / 0.18 / 0.00
  (GPU fault); one 31B file scored 11 times gave 7–12 of 58 (SD ≈ 1.5 tasks)
  [participant, 757588, 761004; sankalpsthakur notebook; coltondowning notebook].
  Host: deterministic inference would not remove this [host, 760126]. Ties break on the
  earlier submission [host, 760126]. Private score comes from the same single run
  [host, 745805, "Both public and private tasks are evaluated during the same 12 hour run"].

---

## 1. Notebooks that matter

Almost every high public score is the same lineage: matterhorn3838 "SuperAgent" →
flexonafft "Budget-Aware v2" / verracodeguacas "Budget-Fit". Kernel listings expose no
score; scores below come from titles or notebook text.

**The canonical 0.20–0.24 recipe:** one `LlmAgent`, `gemma-4-31b-it-qat-w4a16-ct`, no
adapter. It has six tools: `run_command, read_file, edit_file, write_file, get_status,
submit_patch`. Some bundles register the three graph tools but forbid them in the prompt.
Sampling is `temperature 0.2, top_p 0.95, max_output_tokens 8192, thinking_budget 4096,
include_thoughts true`. `eval_config` is `timeout_seconds 240, max_tool_calls 28,
max_time_minutes 8, max_turns 80`. The ZIP has four files:
`agent.yaml, configs/sampling.yaml, eval_config.yaml, prompts/system.md`.

| Notebook (ref) | Score | Model / LoRA | Agent & budgets | Prompt gist / tricks |
|---|---|---|---|---|
| `ryanholbrook/getting-started-gemma-4-developer-agent` (official, 3,190 votes) | n/a | Any of 4; sample has dummy 31B LoRAs | Reference: vLLM TP4, `max_model_len 32768`, `gpu_memory_utilization 0.90`, `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`, compaction `interval 15 / overlap 2 / threshold 14336 / retention 5`, context cache 2048/1800/10 | Host: "uses the same configuration as the scorer" [host, 749191]. Packaging cell: §2 |
| `flexonafft/gemma-4-budget-aware-coding-agent-v2` (top by votes and score) | listed first by score; text claims the parent scored 0.18; one participant re-ran it at 0.17/0.17, another notebook shows 0.22 | 31B, no LoRA | Canonical recipe | Hard limits stated in the prompt. Call plan: calls 1–8 locate, edit **by call 12**, verify 13–20, then `git diff` + `submit_patch`. Literal issue strings, never touch tests, never full suite, `timeout 150 pytest -x -q -k`. Edit-failure recovery: after 2 failures, a heredoc Python replace that asserts exactly 1 match |
| `flexonafft/gemma-4-budget-aware-short-prompt` | text mentions 0.20 | 31B | `thinking_budget 1024`, `max_time_minutes 10` | Shorter prompt variant |
| `verracodeguacas/gemma-4-agent-budget-fit-single-agent` | 0.18 (participant re-runs 0.17/0.12); mean **10.0/58 over 10 draws**, best measured [dariushafshar via dmitriigluzdov notebook] | 31B | Canonical recipe | Budgets chosen from 129 measured runs. "Runs with no source edit by call 12 fail 87%." 8192 output avoids the vLLM length rejection; 240 s because verification may reuse `timeout_seconds` |
| `matterhorn3838/gemma-4-superagent` | 0.18 (per flexonafft) | 31B | Canonical recipe | Original budget prompt |
| `bliverrigpdoge/lb-0-22-3-tweaks-40-tool-calls-no-training` and `ccuuuuy/lb-0-22-4-config-files-no-training` | 0.22 | 31B | `max_tool_calls 40`, otherwise canonical | (1) 40 calls; (2) **fast exit**: one word after `submit_patch`, and submit immediately when calls run out; (3) **pins the issue text at the end of the system prompt via `{problem_description}` / `{hints?}`**, so it survives compaction |
| `denpugovkin/gemma-4-repair-lab-compare-before-you-submit` | 0.22 (exp021); later variants 0.12 | 31B | 28→40 calls, `timeout_seconds 60` in one arm | Changes one scalar at a time. Larger output ceiling and an extra verify paragraph each scored 0.12 |
| `hitarthjain0/gemma-4-agent-what-took-lb-0-12-0-24` | review of the 0.24 bundles | 31B | Canonical recipe | "Bundles that got there did less": one agent, no graph tools, hard call budget, forced early edit. Analyzer sub-agent gave +1/129 (noise). Graph tools returned nothing in 21/21 searches |
| `kawh1111/g4-baseline-024`, `shipship/...lb024-fork` | titled 0.24 | 31B | Canonical recipe | Forks of the 0.24 draw |
| `coltondowning/the-0-24-config-is-below-median` | analysis | — | — | Using muhammedidris28's public per-task records: the config that drew 0.24 is below median locally. Local rate vs best LB draw r ≈ +0.47. "Submission count is the strongest visible correlate of a high draw." |
| `sankalpsthakur/gemma-4-agent-a-setting-change-looks-like-a-rerun` | best 0.20; same file 0.12–0.20 over 11 draws | 31B | 8 paired single-change tests, 582 runs | Only significant change was a **loss**: asking for a line of text before each tool call → 0/24 vs 8/24. Thinking 4096→1024 had no quality change and was 46 s/task faster. A `timeout 20` prefix fixed one hanging task (`rich_3480`). **A rank-16 adapter added 37 s/task** at equal quality. Detecting +3/58 needs about 430 paired tasks |
| `dheerajpiduru/gemma-4-e4b-what-moved-the-score-and-what-didn-t` | **E4B 0.05–0.08** (6 runs); same harness on 31B 0.20/0.17 | E4B, six tools, no adapter | 28 calls / 8 min / think 4096 | **Three 31B→E4B LoRA distillations all lost on held-out tasks.** Adapter 1: 3/87 vs 6/87, hit the call cap 76× vs 6×, no patch 56× vs 4×. Adapter 3 behaved the same way. The adapter learned 31B's exploring, not its landing. Plain E4B fails mostly by submitting a **wrong fix early** (51/57 failures had a patch, 7–20 calls, <3 min). Think 1024 vs 4096: 10 vs 11/115 |
| `kawh1111/g4-e4b-v3b` | re-roll of a 0.08 E4B config | E4B | Canonical budgets | "Every structural experiment since then scored lower (0.01–0.06)" |
| `robinamirbahar/gemma-4-e4b-loop-breaker-developer-agent` | none shown | E4B | `max_tool_calls 24, max_time_minutes 8, max_turns 60, timeout 240`, `max_output_tokens 4096, thinking 2048` | Starts from the starter. Note: an output cap of 4096 doubled edit-JSON errors elsewhere (see §4) |
| `ayush04barai/version-1-added-adaptor` + `ayush04barai/lora-step-2` | listed 2nd by score; score not in text (expects 0.12–0.22 range) | **31B + LoRA r16**, q/o/down_proj, layers 30–59, trained in a 4×L4 Kaggle notebook for 4 h on edit-call targets only | Canonical; `max_output_tokens 6144` | **Shows the adapter shipping path**: a CPU notebook attaches the training notebook's output as a `kernel_sources` input and copies `adapters/main_lora/{adapter_config.json, adapter_model.safetensors}` into a 6-file ZIP. It asserts finite values, lora_B ≠ 0, BF16, the expected base name, and "extra files such as .pyc make the scorer fail" |
| `boristown/gemma-4-e2b-lora-fine-tuning-swe-agent-baseline` | V21 21/60 locally, LB 0.15–0.17 | 31B (despite the title) | 36 calls / 7.5 min / 80 turns / 240 s, `thinking 2048`, `max_output 4096`, five tools without `write_file` | Fail-fast at call 10. **Global clock via a `/dev/shm/.t0` file** that persists across tasks, so the agent can see total elapsed time (unverified whether this holds on the scorer). Strict single `submit_patch` |
| `dmitriigluzdov/gemma-4-public-agent-ideas-and-evidence` | n/a | 31B | — | Catalogue of 187 public notebooks. Budget-Fit averages 10.0/58 over 10 draws vs 8.7 for Budget-Aware v2 over 7. Same author's dataset `gemma-4-serving-and-lora-verification-kit` has a public E4B adapter and 31B steps |
| `lucifer19/same-bytes-two-scores-gemma-4-agent-lab` | 0.12–0.17 | 31B | 28 vs 40 calls | The 40-call / 60 s verifier arm exceeded the runtime (no score) |

---

## 2. Submission format and packaging (for the packager)

### 2.1 What is uploaded
- A **`submission.zip`** of the agent directory, with **`agent.yaml` at the archive root**
  (no wrapping folder). The official packager is
  `shutil.make_archive(..., root_dir=AGENT_DIR)` [code: Getting Started notebook].
- There are **two delivery paths**, both used by participants:
  1. **Direct upload** of the zip through the UI or `kaggle competitions submit`
     [participant, 744807: "submitted with the kaggle CLI uploading a submission.zip"; 749224].
  2. **Notebook output.** A CPU notebook with Internet Off writes
     `/kaggle/working/submission.zip`, and that notebook version is submitted. Every top
     public notebook does this. kernel-metadata: `enable_gpu false`,
     `enable_internet false`, `competition_sources ["gemma-4-developer-agent"]`,
     `machine_shape None`. The adapter arrives as an input from `kernel_sources`
     (training notebook output) or a Dataset.
- Hosted scoring **does not use the personal GPU quota** [participant, 749224]. The scorer
  runs the agent on its own 4×L4 with the patched vLLM 0.19.1 from
  `metric/gemma-4-developer-agent-wheelhouse` (v31 cited in Nov) [host, 744070, 749528].
- **Open, unanswered:** the competition has `kernelsPublishingDisabledDeadline =
  2026-11-25 23:59 UTC` [participant, 759388]. Nobody has confirmed whether new notebook
  versions can still be submitted after that date. [inferred] **Direct zip upload avoids
  this risk.**
- The submission page shows a tiny size (61 KiB for a 467 MiB zip). This is display only
  [participant, 749191]. The Kaggle API can download the stored archive to verify bytes
  [participant, 761004].

### 2.2 Hard limits [code: `swegemma/config.py build_submission_limits`, `adk_submission/discovery.py`]
- **3 GiB total unpacked** (`MAX_SUBMISSION_SIZE_BYTES = 3*1024**3`, adapters included).
  At most 10,000 files, 1,000 YAML files, 50 MiB per YAML, 50 MiB per skill, 500 agents,
  depth 50, 1,000 skills, `LoopAgent` ≤ 500 iterations.
- **Allowed extensions:** `.yaml .yml .md .txt .py .json .safetensors`. Adapter weights:
  **`.safetensors` only**. Anything else (`.pyc`, `.bin`, `.pt`, `.DS_Store`, `.gitkeep`
  without an allowed extension) fails validation.
- **No symlinks** anywhere (an `adapters/` symlink raises `PathTraversalError`).
- **Exactly one declared model** across *all* YAMLs, one of the four
  `gemma-4-{31b,12b,e4b,e2b}-it-qat-w4a16-ct` [code + host 748287]. A stale sub-folder with
  another `agent.yaml` naming a different model caused "Notebook Threw Exception"
  [participant, 758969].
- Generation constraints: `max_output_tokens` 1–32768, `thinking_budget` 0–32768. Defaults
  are 16384 output and 4096 thinking when omitted [code].
- **Directory entries in the ZIP:** one report says archives *with* directory entries
  "fail in an hour without explanation" and recommends `zip -D -X -r` [participant,
  752282]. The official `make_archive` does write directory entries, so this is
  **unverified/contradicted**. [inferred] The safest choice is files-only entries, as the
  top notebooks do with `zipfile.writestr` per file: fixed `date_time (1980,1,1,0,0,0)`,
  mode `0o100644`, `ZIP_DEFLATED`.

### 2.3 Adapter layout and loading [code: `discover_adapters`, `VllmServer.build_cmd`]
- Layout: `adapters/<name>/adapter_config.json` + `adapters/<name>/adapter_model.safetensors`
  (PEFT dir). The adapter name is the path under `adapters/` with `/`→`_`. A bare
  `adapters/<x>.safetensors` becomes adapter `x`. Files named `training_args`,
  `optimizer`, `scheduler`, `scaler`, `rng_state`, `trainer_state` are ignored.
  Name must match `^[A-Za-z0-9_.-]+$` (the starter is stricter:
  `[A-Za-z0-9][A-Za-z0-9._-]*`).
- An agent YAML selects it with `adapter: <name>`. The model id then becomes
  `openai/<name>`, served by vLLM `--lora-modules <name>=<dir>` [participant 743213 + code].
  Different agents may use different adapters of the same base [host, 748287].
- vLLM flags are derived from the submission: `--enable-lora --max-loras <number of
  adapters> --max-lora-rank <bucket>`. The bucket is the max rank (from
  `adapter_config.json` `r`, else tensor shapes) rounded **up** to
  {1, 8, 16, 32, 64, 128, 256, 320, 512}. Unknown rank falls back to 128. **More
  adapters or a higher rank cost KV cache.**
- Tensor key format that loads (official sample, PEFT standard):
  `base_model.model.model.language_model.layers.<N>.self_attn.q_proj.lora_A.weight` (BF16,
  A=[r,in], B=[out,r]). `target_modules` are plain names (`q_proj`, `o_proj`, `down_proj`,
  …). `layers_to_transform` is honoured in the sample config.
- Rank evidence: "We have seen successful submissions with LoRA adapters up to rank 64"
  [host, 749191]. An **E4B + rank-128 zero-B adapter** started on 4×L4 with the official
  wheel (startup ≈ 431 s, HTTP 200) [participant, 760140]. Rank-16 all-7-projection 31B
  adapters (≈ 245–490 MB) have scored [participant, 749191, 755677 comments]. No public
  report of the scorer rejecting `modules_to_save`, embed or `lm_head` LoRA, DoRA or
  rsLoRA was found. Host: **only LoRA adapters** are accepted, so full or merged
  checkpoints are not [host, 743383]. PEFT cannot wrap the QAT `Gemma4ClippableLinear`
  modules directly; people train on a dequantized bf16 copy [participant, 755677, 750713].
- `base_model_name_or_path` in `adapter_config.json`: not checked by the loader code read
  here. Ayush's packager asserts it anyway. Keep it honest
  (`google/gemma-4-e4b-it-qat-w4a16-ct`).
- Known LoRA serving history (all reported fixed on the current wheel): adapters silently
  zeroed by the double-registered decoder layers (fixed in wheel v23) [743508];
  KV-cache/OOM at startup when CUDA graphs are captured twice (fixed by
  `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`, which the scorer uses) [749191, 744331].
  With LoRA the 31B KV cache drops from about 45k to 27.7k tokens, and **decode is about
  11–25% slower** [749191, 760309, 751596].
- **Thinking with LoRA:** an adapter trained on targets without the served thought text
  learned to skip thinking. 0/109 calls had reasoning, and tool calls then leaked as
  plain text. It was fixed by training on the exact served thought tokens
  [participant, 758968].

### 2.4 `eval_config.yaml`
- The scorer reads **only** `timeout_seconds, max_tool_calls, max_time_minutes,
  max_turns` under `evaluation:`. **If a field is omitted, there is no limit** [host, 743063].
- **Do not write `null`**: the reference reader does `int(None)` and `float(None)`
  [participant, 760140; matches the Getting Started cell we read]. Omit the key or give
  a number.
- `timeout_seconds` is the per-command timeout. Whether it also bounds hidden
  verification is disputed. Budget-Fit says `verification.py` reuses it; the host said
  "The pytest run in the scorer gets a timeout of 300 seconds" [host, 748428]. The
  Getting Started notebook reads a separate `verification_timeout_seconds`. [inferred]
  ≥ 240 is safe either way.
- The harness's 80% budget warning is keyed to `max_tool_calls`, not time
  [participant, 748618].

### 2.5 Skills (if used)
- Skill names must be lowercase kebab-case. `repo_navigation` failed to compile and
  showed up as **0.00 with no error** [participant, 758854].
- Skill scripts appear to run **outside the task sandbox**, so a BM25 skill indexed its
  own folder [participant, 758854/758547, unverified].

---

## 3. Scoring run, time budget, queue (the coordinator's priority questions)

1. **Concurrency:** tasks run **sequentially** [host, 743063]. Parallel LLM calls: the
   host first said "we don't support parallel calls" [743964]. The 12B/E4B announcement
   later suggests `ParallelAgent` for concurrent LLM calls with sequential tool calls
   [748287]. ADK 1.36 has a known ParallelAgent+tools bug, and the host declined to
   migrate to ADK v2 [748287]. Treat parallelism as unreliable.
2. **Exceeding 12 h: the whole submission fails** ("Notebook Timeout" / "exceeded the
   allowed runtime"), with **no partial score**, and the daily slot is used [host 743063:
   "hitting the 12-hour limit will error"; the planned unfinished=0 fix was abandoned
   (743063, 749597); participant 752017 confirmed on 2026-10-22]. Patch validation
   (~2 h, skipped for tasks without a patch) is outside the 12 h [host, 743663]. That is
   why some runs show 15–16 h wall time [761733]. Queue time is excluded [747519].
   Whether vLLM startup is counted was never answered.
3. **Budgets people use and observed times:**
   - 31B: **28 calls / 8 min / 80 turns / 240 s** is the standard that finishes. Scoring
     runs took about **8.9–11.9 h** [752017]. A 31B task has median 265 s, mean 326 s,
     p95 640–800 s [748618]. Variants that timed out: 28 calls / 8 min with a skill,
     28 / 7 min [750350]; 40 calls / 8 min / 60 s verifier [lucifer19]; 60 calls / 10 min
     [748287]; 8 min + extra full-file test reruns [752017]; recent 8 min / 28 calls
     [761467].
   - 12B at 8 min **did not finish within 12 h** [750974].
   - E4B: everyone used 28 calls / 8 min or less. Measured E4B time per task: mean
     72–190 s [dheerajpiduru], 89–181 s, about 300–355 s caps [JODL, 760014], and
     "1.8 of 5 min" [750974]. No public E4B timeout report was found.
   - Kaggle 4×L4 sequential throughput is about **900 s per million model tokens**
     (31B), and per-task Kaggle minutes are about 1.25× B40-local [participant, 747857].
   - Per-task `max_time_minutes` is implemented as `asyncio.timeout` around the agent
     (swegemma 0.2.7) [748443]. It may not kill in-flight generation or child processes
     promptly [761467, unverified].
4. **Adapter submission errors:** see §2.3. Current-wheel failures without a host-confirmed
   cause: rank-16 31B adapters that scored once and errored once [749191]; LoRA bundles
   scoring 0.00 or "exceeded runtime" [755677, 749191]. Several 31B LoRA runs gave the
   *identical* score repeatedly (0.15 ×5 with a zero adapter) [759514], unexplained. No
   report of a QAT-w4a16 E4B LoRA *load* failure on the scorer was found. One E4B
   "incorrect format" error appeared on an adapter-free bundle that is unchanged except
   for the model line, and is probably infra [752128].
5. **Queue and turnaround:** the host reported on 2026-11-19 a queue of ~8–9 h, runtime of
   ~9–10 h and scoring of ~2–2.5 h, about **20–24 h end-to-end** [760471].
   Participants now report **29–40 h** [760471 comments]. Rules: **1 submission/day and
   only 1 pending at a time** [747519]. A submission still pending at the deadline: is it
   eligible? Unanswered [760471]. [inferred] Since today is 2026-11-26, we have at most
   about 4–5 more scored submissions; the last safe submission is about 2026-11-30 to 12-01.

---

## 4. Forum: failure modes and gotchas

| Failure | Evidence |
|---|---|
| Platform errors used up slots: "requested more CPU/GPU…", GPU outage, queue >15 h → "Kaggle Error", "Notebook Threw Exception" incidents (Oct 21–22), and a faulty GPU since Oct 12 giving silent 0.00 (~125 subs) | [host 743683, 744807, 747519, 751339, 761004]. Hosts reran some failures; a slot is not refunded automatically |
| Whole-run timeout from over-generous budgets | §3; [743063, 752017, 748287 comments] |
| Context overflow (`ContextWindowExceededError`) **discards the patch even after successful edits** (generic except path skips the `git diff` fallback) | [participant, 744692]. Keep `max_output_tokens` ≤ 8192 so prompt+output ≤ 32768 |
| `include_thoughts: false` **no longer disables thinking** since adk_submission 0.2.13; `thinking_budget: 0` does | [host-confirmed, 747914] |
| Compaction summarizer drops all tool calls/responses; summary call ignores submission sampling | [participant, 754783, 753225] |
| Extra agent folder with another model; `.pyc` files; skill name with underscore | [758969, ayush notebook, 758854] |
| `null` budget values | [760140] |
| Graph tools return nothing (exact FQN ids; no async functions in graphs; private tasks touch no async code per host) | [758854, 745998, 746250] |
| Hanging test commands (e.g. `rich_3480`); wrap commands in `timeout N` | [sankalpsthakur notebook] |
| Prompt that asks for text before each tool call → 0/24 | [sankalpsthakur notebook] |
| Local gold-patch failures (fastapi `inline_snapshot`/`dirty_equals`, requests httpbin) are public-env artifacts; private gold patches verified | [743973, 751487, 760595, 752848] |
| `read_file` truncates at 150 lines; pass explicit start/end | [participant, 755291] |
| Rules: distillation from external/proprietary LLMs allowed if their licence terms permit [host, 742807]; training on 31B outputs is fine [host, 743964]. The published dev repos (fastapi, rich, requests, httpx) are **not** in the hidden set [host via 752017/747248]. Tasks were filtered with a strong commercial model [host, 748428]. Hand-built or SVD LoRA: no host ruling [756792, 759848] | |

---

## 5. Comparison with our setup and top-10 ideas

Our profile `profiles/e4b-skills/validated-workflow`: E4B, one `LlmAgent`, six tools (no
graph tools), `temperature 0.2, top_p 0.95, max_output_tokens 8192, thinking_budget 4096,
include_thoughts true`. `eval_config` is `timeout_seconds 300, max_tool_calls 100,
max_time_minutes 180, max_turns 500`. It uses no `{problem_description}` pinning and no
adapter. Our plan is E4B + an OPD LoRA.

**Calibrate expectations:** "best public 20–24%" is a **31B** number. Public **E4B** is
0.05–0.08 (3–5/58), and the reference for the small-model prize is E4B, not 0.24.

Prioritized:

1. **Fix `eval_config` before anything else (show-stopper).** `max_time_minutes: 180` and
   `max_tool_calls: 100` can push the sequential ~120-task run past 12 h, which voids the
   whole submission [743063, 752017]. E4B tasks average 1.5–3 min, so the risk is in the
   tail. Use ~**5–6 min, 28–40 calls, 80 turns, timeout_seconds 240–300**. Size it from
   our own p95 × 120 + setup (≤ ~9.5 h).
2. **Gate the LoRA on paired, repeated local runs, and keep a no-adapter final.** Every
   published 31B→E4B distillation lost to base E4B: dheerajpiduru 3/87 vs 6/87; JODL
   SFT/DPO lost (pure base 14–15 vs 12.9/114); Nir got 0.12 vs base 0.13–0.15. The failure
   is always the same: teacher-style exploration hits the call cap with **no patch**.
   OPD is on-policy, which may avoid this, but measure the **cap-hit and no-patch rates**
   alongside solves. Use one final for adapter and one for base-E4B unless the adapter
   wins by more than ~3 tasks over several repeats.
3. **A/B the thinking budget for E4B: 0 vs ~1024 vs 4096.** JODL: E4B zero-think 16/114
   vs think-4096 10/114 (their best custom setting was 768–1024). dheerajpiduru: 1024 vs
   4096 was 10 vs 11/115 (noise). Use `thinking_budget: 0`, not `include_thoughts:
   false`, to disable [747914]. **Train and serve with the same thinking regime**,
   because the OPD adapter otherwise sees an off-distribution prompt.
4. **Train on served thought tokens; verify the adapter keeps `reasoning_content`
   non-empty under vLLM**, or tool calls leak as text [758968]. Our contract already
   retains reasoning. Add a serving smoke check to the packager QA.
5. **Keep the adapter cheap: one adapter, rank ≤ 64 (host-confirmed scored), attached to
   the root agent.** Each extra adapter raises `--max-loras`; a higher rank bucket costs KV
   cache. LoRA adds 11–25% decode time [749191, 760309, sankalpsthakur +37 s/task]. Budget
   the time cap with the adapter's speed, not base speed.
6. **Pin the issue with `{problem_description}` (and `{hints?}`) in the instruction**, as
   the 0.22 notebooks do. The native compactor drops tool payloads [754783], so the task
   text survives compaction only if it is pinned.
7. **Keep `max_output_tokens` at 8192; never shrink it below about 4096.** Overflow
   discards a finished patch [744692]. A 2560 cap doubled edit-JSON errors on E4B [760014].
8. **Prompt for E4B's real failure mode: early wrong fixes, not timeouts.** Plain E4B
   submits a wrong patch early, with most of its budget left [dheerajpiduru]. A "run the
   related test, read the error, fix once, then submit" loop gave a small gain
   (0.05→0.065 average) [758969]. "Don't submit before minute 3" gave 0.01, and long
   31B-style prompts gave 0.03 [758969]. Add a fast exit after `submit_patch` and
   `timeout`-wrapped targeted tests.
9. **Packager QA (cheap, saves slots):** files-only ZIP at root; allowed extensions; no
   symlinks or `.pyc`; one `model:` across all YAMLs; numeric (non-null) budgets; adapter
   dir with `r` in its config, BF16, finite, non-zero `lora_B`, key prefix
   `base_model.model.model.language_model.layers.`; kebab-case skill names. Run
   `validate_directory` + `compile_submission` + `discover_adapters` from the pinned
   wheel. Then run a 4×L4-like vLLM start with `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`
   and confirm `/v1/models` lists the adapter and a long (≥ 20k-token) prompt returns.
10. **Plan the remaining slots for noise.** SD is about 1.5 tasks per draw, and a single
    LB difference under ~0.05 is noise [coltondowning, 758969]. Turnaround is 20–40 h with
    1 pending. Pick finals by the mean of local repeats on held-out tasks. One of the two
    finals must be E4B/E2B to be eligible for the small-model prize [751104].

Leads worth a quick local check (unverified):
- An SVD-derived rank-128 LoRA that "reproduces the correction" the E4B
  `per_layer_model_projection` tensor needs was claimed to be worth about 3 tasks on a
  small-model submission [participant, 759848; no host ruling on eligibility]. This hints
  at a QAT/serving deficiency in E4B's per-layer projection. Check our E4B logits against
  bf16.
- A global elapsed-time file in `/dev/shm` across tasks (boristown notebook). Whether
  `/dev/shm` persists between tasks on the scorer is unknown [745975 unanswered].

---

## 6. Addendum: checks run on 2026-11-26 while building the packager

These are measured locally, not forum reports.

- **Submission path:** a direct `submission.zip` upload. The Evaluation page says the scorer "runs your uploaded
  `submission.zip`". This account has **no submissions yet**, so no Kaggle-scored archive exists to copy.
  `pack_submission.py` follows the organizer packaging cell and the forum constraints: files-only entries,
  `agent.yaml` at the root, the allowed extensions and numeric budgets.
- **Base checkpoint identity:** in Kaggle `google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2`, `config.json` and
  `generation_config.json` are byte-identical to our local `google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aa` copy, which
  OPD trains on. `model.safetensors` has the same size (11,513,861,828 bytes) but its hash was not compared: the
  download stalled. Adapter A/B shapes match the local weights for all 258 targeted projections. The 18 KV-shared
  layers carry no k/v LoRA.
- **Chat template:** Kaggle's E4B template differs from the HF revision. With thinking off (the OPD regime), a
  rendered tool loop, the first user turn and a nudge are **identical**. The one difference: a `null` tool
  argument renders as `None` on Kaggle. With thinking on, tool-loop renderings differ. Do not compare against the
  31B template: it differs again.
- **Sampling, train vs scorer:** OPD rollouts send `top_k: -1` and start vLLM with `--generation-config vllm`. The
  scorer sends only what the YAML sets. The dry run confirms `temperature 1.0, top_p 1.0`, plus
  `chat_template_kwargs.enable_thinking=false` for `thinking_budget: 0`. vLLM therefore applies the checkpoint's
  **top_k 64**. Host compaction calls send **no sampling and no max_tokens**, so they get T=1, top_p 0.95, top_k 64.
  Both are routed to the adapter (`openai/opd`).
- **OPD student task durations** (144 completed training rollouts, 5090, 24 concurrent): mean 99 s, p50 87 s,
  p95 175 s, max 402 s. A **4-minute cap** keeps the sequential worst case at 10.2 h (10 min server start +
  120 × (4 + 1 setup) min). At 5 minutes it is 12.2 h, over the limit. This is also within the forum's E4B
  practice (≤ 5–8 min).
- **LoRA compatibility with the scorer's vLLM 0.19.1:** keys, packed modules, `PEFTHelper` fields, rank bucket 32 and
  `max_lora_rank` sizing all pass, as read from the 0.19.1 wheel source and the `adk_submission` server code. An
  actual 0.19.1 GPU load was **not** run: both visible GPUs were in use by OPD.
