# Small-model harness engineering for Inkling-2-Mini in Pi

Date: 2026-11-24. This is literature research plus one local bash prototype. No episode was run, and no GPU, Docker container or running process was touched. Notes and the tested helper code are in `research_notes/Small model harness engineering/notes.md`. This report extends `reports/Agent harness optimization methods.md` and does not repeat it. The SWE-agent ACI ablations, the SWE-smith repetition statistics, the Complexity Trap headline numbers, the R2E-Gym verifier scaling, and the temperature and statistics material are all covered there.

**Bottom line.**
- **The failure has a name.** Our failure is what Cuadron et al. call *analysis paralysis*: the agent plans without acting. Smaller models do it more, and it costs non-reasoning models the most ([Overthinking](https://arxiv.org/html/2502.08235)).
- **What a small model can and cannot use.** The sources agree on three points.
  - It uses state and budget only when the system restates it **at the end of the newest context**, on every step ([BATS](https://arxiv.org/html/2511.17006v1), [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)).
  - It gains from more *interaction*, not from more per-step thought ([TTI](https://arxiv.org/html/2506.07976v2)).
  - It cannot do meta-work such as inventing tools, keeping notes, or judging its own diff ([Live-SWE-agent](https://arxiv.org/html/2511.13646), [self-preference](https://arxiv.org/abs/2404.13076), [Tyen et al.](https://arxiv.org/abs/2311.08516)).
- **So:** move every behaviour we need into fixed shell machinery that rides on the `. /tmp/w;` prefix, which the model follows 94–99% of the time. Make scarcity real rather than just announced. Give the reviewer an executable, adversarial job.

## 1. What the sources say about our failure (low commitment under compaction)

| Our observation | What the literature says | Source |
|---|---|---|
| Inkling reads for 58 calls between first touching the owner file and editing it, and writes "Now I understand…" 7–9 times per at-limit failure | *Analysis paralysis*: the agent plans and re-plans with little progress in the environment. A higher overthinking score predicts lower resolve rates. The slope is −15.9 for non-reasoning models against −7.9 for reasoning models. Smaller models overthink more (Qwen2.5 family mean 5.0). On o1 low effort, picking the lower-overthinking of 2 samples raised the resolve rate from 21.0% to 27.3% | [Cuadron et al. 2025](https://arxiv.org/html/2502.08235) |
| Summaries say "still investigating" (81% restate the environment), and 33% say nothing was edited after an edit | LLM summaries "act as a reinforcing signal, encouraging the agent to keep going" and "mask failure signals that would otherwise prompt earlier termination". Trajectories run about 15% longer than with observation masking | [Complexity Trap](https://arxiv.org/html/2508.21433v3) |
| The summarizer sees only the agent's text, so code, paths and edits are lost | Generic compression drops the decisive details: "a file path or an API parameter can derail the entire workflow". Naive summarization cut gpt-4.1 on AppWorld from 56.0 to 43.5. A small agent (Qwen3-14B) gained 32–46% relative once compression kept the right details | [ACON](https://arxiv.org/html/2510.00615) |
| A call clock at the start of stdout was ignored 170 times in a row; the host warning at the end of the result was quoted in 57 of 60 at-limit episodes | Budget awareness works when a used/remaining block is **appended after every tool response**, together with a regime policy. Gemini-2.5-Flash went from 14.7 to 17.3 on HLE-Search, and the tracker at budget 10 matched plain ReAct at budget 100. Manus rewrites todo.md to recite goals "into the end of the context". When instructions conflict, the one nearer the end wins | [BATS](https://arxiv.org/html/2511.17006v1); [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus); [GPT-4.1 guide](https://developers.openai.com/cookbook/examples/gpt4-1_prompting_guide) |
| 86% of reads after a compaction repeat an already printed range (Sol: 81%) | After a compaction, the 3 retained tool pairs are the model's few-shot context. "Uniform" action–observation history makes agents imitate their own pattern ("don't get few-shotted"). **Inference:** three retained reads demonstrate reading | [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) |
| Notes, specs and periodic rules are followed 0–10% of the time | Weak models fail at meta-tasks: asking GPT-5-Nano to create its own tools cut it from 44% to 14%. Instruction following degrades with density and favours earlier instructions | [Live-SWE-agent](https://arxiv.org/html/2511.13646); [IFScale](https://arxiv.org/abs/2507.11538) |
| Effort 0.99 does not edit earlier. Inkling writes 486 thought chars per call, against Sol's 24 | On Gemma 3 12B, a prompt-only "check again" that adds interaction raised WebArena success from 23.8% to ≥28%. Forcing more per-step thinking plateaued at about 26%. Per-step best-of-n gained least | [TTI](https://arxiv.org/html/2506.07976v2) |
| The reviewer approves 42 of 50 wrong fixes | Models score their own outputs higher. They cannot *find* errors but can *fix* them once the error is located. Small models self-correct only with a strong verifier deciding when | [Panickssery et al.](https://arxiv.org/abs/2404.13076); [Tyen et al.](https://arxiv.org/abs/2311.08516); [Zhang et al.](https://arxiv.org/abs/2404.17140) |

**Gap.** No paper studies a compactor whose summarizer cannot see tool calls. That is the ADK `LlmEventSummarizer` default and unusual. The nearest evidence is ACON and the Complexity Trap. Our own trace statistics are the strongest evidence for this exact setup.

## 2. Ranked recommendations

Ranking = expected effect × strength of evidence ÷ risk, within our editable surface. Items 1–3 are shell machinery, item 4 is the reviewer, items 5–6 are prompt and window economy, and items 7–8 are budget and packaging. c114 and c115 are already running; numbers 1–3 refine c115 and do not replace it.

### 1. A system-recited state line at the end of every result, with budget regimes (refines c115)
- **Mechanism.** The EXIT trap of the sourced helper prints one stderr line after each command. The line holds:
  - the command count against the budget;
  - the files changed, with `git diff --shortstat`;
  - the **last check result** (PASS/FAIL and the command number);
  - one phase instruction chosen from the state: "N search commands left", "0 search commands left: edit now", "run chk, fix, repeat", or "fix siblings, then reviewer, submit".
- **Why it should work.** Because the last 3 tool pairs survive compaction verbatim, the state is always present 3 times in the retained context. The summarizer cannot corrupt it, and it is the last thing before generation.
- **Evidence.**
  - BATS's tracker sits in the same place and shape: used/remaining after each tool response, plus a high/medium/low/critical policy. It gained +1.0 to +2.6 points on frontier models and matched a 10× budget ([BATS](https://arxiv.org/html/2511.17006v1)).
  - Manus recites goals at the end.
  - Our 57 of 60 (end-of-result field) against 0.4% (start-of-stdout clock).
  - The GPT-4.1 guide: an instruction nearer the end wins a conflict.
- **What to add beyond c115.**
  - The last check result. This makes the line a substitute for Sol's habit of running `git status` after a compaction: it tells the agent the edit exists *and whether it works*, so the agent iterates rather than re-reading.
  - Remaining-budget wording that reaches 0. The countdown form is the only one shown to trigger edits.
  - Keep the line under about 160 chars, so 3 copies stay cheap.
- **Expected effect.**
  - If the line is obeyed, the first edit moves from the 21–80 call range into the first context window, and at-limit episodes drop from about 25% (pool) and 40% (external) toward 10–15%.
  - First-edit calls 1–10 solve 96%, against 36% at 190+. That is correlational and confounded by task difficulty (see section 4).
- **Risk.**
  - Like c111, the model may ignore a line that has no consequence. Item 2 adds the consequence.
  - The count covers `run_command` only, so it undercounts.

### 2. Make reading cost something: lock shell reading after N commands with no change ("earned reading")
- **Mechanism.** When the command count is ≥ G (prototype: 25) and `git status --short --untracked-files=no` is empty, the helper redefines `grep sed cat head tail find` as functions. These print `[reading is locked: N commands, no file changed. Edit the code you suspect now; git checkout FILE undoes it]` and return 1.
  - Exemptions: `sed -i` and stdin-only `cat` (heredocs) still work.
  - Any change in the workspace unlocks reading, whether it comes from `edit_file`, `write_file` or `sed -i`.
  - The `read_file` tool still works, so the gate adds friction without fully blocking reading.
- **Why it should work.** It turns an *announced* scarcity, which Inkling ignores, into a *real* one, which it obeys. The host's 10-call field triggers an edit within 12 calls in 24 of 27 cases. Bans on a command type are followed (git log: 4.2 → 0.4 uses per episode).
- **Evidence.** No paper tests this directly, so it is **inference**. It follows from three things:
  - scarcity-driven commitment in our traces;
  - BATS's "critical regime" policy, which stops the depleted tool;
  - Anthropic's advice to steer agents with truncation and error messages that "clearly communicate specific and actionable improvements" ([Writing tools](https://www.anthropic.com/engineering/writing-tools-for-agents)).
  The draft-first framing ("a wrong draft costs one call") is already in c115's prompt.
- **Implementation.** About 400 chars on top of item 1. Tested locally:
  - count, lock and unlock;
  - heredoc pass-through and `sed -i`;
  - re-lock after `git checkout`.
  Bugs found while testing: the trap must call `command sed/head/cat`, and the `-i` match needs `case " $* "`.
- **Expected effect.** This is the largest potential lever on the 25–49% of episodes that reach the limit: it converts them into early drafts plus iteration. The sign on the always-solved tasks is unknown.
- **Risk.**
  - Junk "unlock" edits, such as comment changes. These are harmless to the hidden tests but noisy; the agent can revert them with `git checkout`.
  - A worse first edit on tasks that today pass with a last-minute patch (27 such solved episodes).
  - The agent reading through `python -c` instead.
  - **Test it as its own arm (c115 + gate), paired with c115 on hard37.** First read the share of first edits within 3 calls of the lock, and how often a junk edit is reverted.

### 3. A one-call edit→check loop (`chk`) with tail-shaped output
- **Mechanism.** The helper defines `chk [test paths]`. It runs:
  - `py_compile` on the changed `.py` files;
  - `/tmp/repro.py | tail -20`;
  - `pytest -q -x <paths> | tail -25`.
  It records PASS/FAIL in `/tmp/chk`, which item 1 recites. Each iteration then costs 1 call instead of 2–3. The tail is kept because `run_command` truncates stdout at 5,000 chars *from the top*, which removes the pytest summary and the end of tracebacks.
- **Evidence.**
  - SWE-agent's lint-guarded edit gained +3 points (in the earlier report).
  - mini-swe-agent truncates long output to head 5k + tail 5k and adds a warning to narrow the command ([mini-swe-agent config](https://github.com/SWE-agent/mini-swe-agent)).
  - Anthropic recommends consolidated tools that return only the relevant lines ([Writing tools](https://www.anthropic.com/engineering/writing-tools-for-agents)).
  - Live-SWE-agent's self-made edit tools report success or failure explicitly, because `sed` reports success even when nothing changed ([Live-SWE-agent](https://arxiv.org/html/2511.13646)).
  - Sol packs 3.1 shell commands into each `run_command` against Inkling's 1.5, and runs 7.5 checks after its first edit against Inkling's 4. TTI: interaction beats per-step thought.
- **Expected effect.** More edit→test cycles after the first edit, where Inkling makes 1 more edit and Sol 7.5. Fewer syntax-broken last-minute patches (5 external cases). Fewer chars per check, so fewer compactions.
- **Risk.**
  - `chk` is a new verb the model must adopt. Mention it in the status line ("run chk"), not just in the prompt.
  - It must not hide a failing exit code: the prototype keeps `PIPESTATUS`.

### 4. Turn the reviewer into an adversarial, differential tester with a mechanical verdict
- **Mechanism (reviewer.yaml, ≤7,000 chars).**
  1. **Do not pass the author's claim.** The description becomes "call with the word `review`". The instruction tells the reviewer to ignore any explanation in the request. Its inputs are the task text (`{problem_description?}`) and `git diff`.
  2. **Adversarial objective.** "Your job is to write a check that FAILS on this patch. You succeed only by showing a failing output."
  3. **Differential.** Run the same probe on HEAD (`git stash` → run → `git stash pop`) and on the patch, and print both outputs. This is what Sol's reviewer did to reach 62% first-round PROBLEMS.
  4. **Mechanical verdict.** `VERDICT: PROBLEMS` only if a probe printed a failing assert or a HEAD/patch difference that the task does not ask for. Quote that output and its `file:line`. Otherwise `VERDICT: OK`, with no opinions.
  5. **Persist the result.** `output_key: review` and `{review?}` in the root instruction, so the verdict survives compaction.
- **Evidence.**
  - CodeMonkeys generates tests in a separate state machine, without seeing the edit. Its selector model writes *distinguishing* tests. Selection closed half of the random-to-oracle gap (45.8 → 57.4, oracle 69.8) ([CodeMonkeys](https://arxiv.org/html/2501.14723)).
  - S* uses distinguishing inputs plus execution, and lets a 3B model beat GPT-4o-mini ([S*](https://arxiv.org/abs/2502.14382)).
  - Differential testing exposes that 29.6% of "plausible" SWE-bench patches behave differently from the reference ([PatchDiff](https://arxiv.org/abs/2503.15223)).
  - Models cannot locate errors but can fix them once located ([Tyen et al.](https://arxiv.org/abs/2311.08516)). Hence: report the location and the output, not a judgement.
  - Self-preference argues against framing the review around the author's claim ([Panickssery et al.](https://arxiv.org/abs/2404.13076)).
- **Expected effect.** It catches the (d) class, incomplete sibling variants (10–11 external failures per setup, and marshmallow_1524 in 4 of 4 runs), and some wrong-semantics fixes. Modest: +1 to +3 on 92. The reviewing model is still Inkling ([Zhang et al.](https://arxiv.org/abs/2404.17140)).
- **Risk.**
  - More PROBLEMS verdicts also means more reviewer-induced wrong turns (icalendar_880). The "task must support it" filter and the requirement for a failing output limit this.
  - The child's context can approach the 24.5k ceiling. Keep "≤10 tool calls" and `| head -150` on the diff.

### 5. One worked trajectory instead of rules, with the key behaviour first and restated last
- **Mechanism.** Replace the remaining rule bullets with a generic example of about 700–900 chars: 8–10 calls with their status lines. For example:
  - grep the task names → `sed -n` 60 lines of the owner function → write `/tmp/repro.py`, which fails;
  - **draft edit at call 5** → `chk` FAIL → adjust → `chk` PASS;
  - grep the same idiom for siblings → fix the twin → `chk tests/test_x.py` PASS → reviewer → submit.
  State the one critical behaviour ("edit as soon as you can name the lines; the edit is your memory") **first** in the prompt. The status line already restates it last.
- **Evidence.**
  - The think tool alone lifted τ-bench airline from 0.33–0.37 to 0.40. Adding an optimized prompt *with examples* lifted it to 0.57–0.58 ([Anthropic think tool](https://www.anthropic.com/engineering/claude-think-tool)).
  - Anthropic recommends "diverse, canonical examples" over a laundry list of edge-case rules ([Context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)).
  - Trajectory exemplars beat plan-style exemplars: +56% relative step success on Mind2Web ([Synapse](https://arxiv.org/abs/2306.07863)).
  - The GPT-4.1 guide says to add examples and also cite their key behaviour in the rules, and to place instructions at both the start and the end ([GPT-4.1 guide](https://developers.openai.com/cookbook/examples/gpt4-1_prompting_guide)).
  - IFScale: more instructions means lower adherence, with primacy bias ([IFScale](https://arxiv.org/abs/2507.11538)).
  - Our own data: the c005 workflow prompt scored +13 over the default, while more rules hurt.
- **Expected effect.** Small on its own (0 to +2). It mainly raises adoption of items 1–3, because the model sees `chk` and the status line used in context.
- **Risk.**
  - Imitation of surface details. Keep the example repo-agnostic and short, and do not repeat it per step (Manus: uniform history makes agents brittle).
  - Do not add a persona: 162 personas gave no gain ([Zheng et al.](https://arxiv.org/abs/2311.10054)).
  - Do not add "plan extensively". That GPT-4.1 advice is for a frontier model and is the opposite of what Inkling needs.

### 6. Window economy: keep the retained pairs small and high-signal
- **Mechanism.** In the helper:
  - `g` = `grep -rn --include=*.py -m 3 "$@" . | head -40`, which caps matches the way Live-SWE-agent's search tool caps at 20 and skips `.git`;
  - `o FILE` = outline (`grep -nE '^\s*(class|def|async def) '`), used instead of a whole-file `cat`.
  - The prompt shows `sed -n` ranges of about 60 lines in the example.
  - Do **not** override `cat` or `sed` semantics outside the lock: pipelines depend on them.
- **Evidence.**
  - Sol gets 14.3 calls per compaction against Inkling's 9.1, and 18 of 22 Sol first edits land before the first compaction.
  - Failed Inkling runs `cat` 6–7 whole files per episode.
  - Size limits written as rules are not followed (median 74–80 lines against a 60-line rule), so a shell default is needed.
  - Anthropic: truncate with steering text, and prefer search that returns relevant lines plus context.
  - SWE-agent's 100-line window beat full-file views (earlier report).
- **Expected effect.** Fewer compactions before the first edit, which is the precondition for items 1–3 to act inside one context window. Small direct effect.
- **Risk.** Adoption of new verbs is uncertain. The window gain is lost if the model ignores `g` and `o`.

### 7. Budget: raise `max_tool_calls` only after commitment moves, and spend it on iteration
- **Mechanism.** Keep 200 calls and 60 minutes until item 1 or 2 shows first edits before call 30 in most episodes. Then test 300–400 calls paired with them. Optionally lower the command timeout from 300 s to 120–180 s, because long test runs consume the 60-minute wall clock.
- **Evidence.**
  - SWE-Dev 32B went from 34.0% at 30 rounds to 36.6% at 75, with most of the gain between 30 and 45 rounds. "Larger models benefit more significantly from extended iteration scaling" ([SWE-Dev](https://arxiv.org/abs/2506.07636)).
  - Plain ReAct plateaus as the budget grows; only budget-*aware* agents convert extra budget into accuracy ([BATS](https://arxiv.org/html/2511.17006v1)).
  - Ours: the first edit follows the host warning, so 400 calls only moves it to about call 390 (c113: 0 of 4 finished episodes solved).
- **Expected effect.** About 0 alone. +0 to +2 combined with item 1 or 2, on tasks where even Sol needed 200+ calls.
- **Risk.** The wall clock: 200 calls already take 13–51 minutes.

### 8. Packaging: get the helper out of the 4,000-char prompt
- **Mechanism.** The full helper (items 1–3 and 6) is about 2,000 chars, too much next to the workflow text. Options, in order:
  - (a) Minify. Drop item 6's verbs first.
  - (b) A root `SequentialAgent [setup, pi]` whose `setup` LlmAgent has only `run_command`. Its instruction (≤7,000 chars) is "run exactly this one command, then reply DONE". The c108 finding that "a stage with tools never ends" was about an open-ended stage; this one is a single fixed command, so it should end. That is untested.
  - (c) Check whether ADK skills can ship script files into the workspace. This was not explored.
- **Risk.**
  - For (b): the stage may not end, and the root then never sees the setup, so it needs a fallback line in the prompt ("if /tmp/w is missing, run setup").
  - Copy errors when the model retypes 2k chars. c111's shorter helper was set up and used (94–99% prefix use), but a 2k-char copy is untested.

## 3. Avoid

| Avoid | Why |
|---|---|
| Asking the model to write its own tools, notes, todo files or specs | Weak models collapse on meta-work: GPT-5-Nano went 44 → 14 ([Live-SWE-agent](https://arxiv.org/html/2511.13646)); our notes and spec compliance is 0–9%. Recitation works only when the *system* writes it ([Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)) |
| More rules, and periodic, counted or event-triggered rules | Adherence falls with density, with primacy bias ([IFScale](https://arxiv.org/abs/2507.11538)); ours: periodic 5–10%, event 6.4% |
| A status or clock line at the start of stdout, or wording with slack ("call 31 of 200") | Ignored 170 times in a row (c111); the end of the result and a countdown to 0 are what work |
| More per-step thinking (higher effort, "plan extensively", "wait and think") | Budget forcing plateaus and adds interaction less than "check again" does ([TTI](https://arxiv.org/html/2506.07976v2)); overthinking predicts failure ([Overthinking](https://arxiv.org/html/2502.08235)); e99 was null |
| A reviewer that reads the diff given the author's summary | Self-preference ([Panickssery](https://arxiv.org/abs/2404.13076)); error-finding fails ([Tyen](https://arxiv.org/abs/2311.08516)); ours approved 42 of 50 wrong fixes |
| In-episode best-of-k chosen by the same model | Per-step best-of-n gave the smallest gains ([TTI](https://arxiv.org/html/2506.07976v2)); model selection without execution-based filtering underperformed voting ([CodeMonkeys](https://arxiv.org/html/2501.14723)); at 200–400 calls, k ≤ 2 fits and children overflow at about 24.5k tokens. Multi-candidate selection belongs to the host (pass@k + tests), not the episode |
| Tool-using stages in a staged pipeline (localize → reproduce → fix), planner stages, heavy reading in children | Measured negative or null here; tool stages do not end; the main agent re-reads what children report in 44 of 45 cases |
| Personas or role-play | No gain over 162 personas ([Zheng et al.](https://arxiv.org/abs/2311.10054)) |
| Raising the call budget alone | Diminishing returns, larger for small models ([SWE-Dev](https://arxiv.org/abs/2506.07636)); the edit follows the warning wherever it sits |
| Overriding `cat` or `sed` output semantics (beyond the explicit lock) | Breaks pipelines and heredocs silently; annotate or lock explicitly instead |

## 4. Caveats and what to measure first
- **Confounding.** Within mixed tasks, first-edit timing did not separate solved from failed runs (10 against 11). The 96%-by-call-10 figure is partly task difficulty, so items 1–2 must be judged on solves, paired, not on first-edit timing alone.
- **Evidence transfer.** Frontier-model evidence (BATS, the GPT-4.1 guide, the think tool, CodeMonkeys) gives the direction only. Small-model evidence (Live-SWE-agent Nano and Mini, TTI on Gemma 3 12B, ACON on Qwen3-14B, Overthinking by size) is the stronger guide for us.
- **Test plan.** Run c115 against c115+gate (item 2), then add `chk` + recited check (item 3), then the reviewer (item 4). For each arm, read in this order:
  1. the share of first edits within 3 calls of the lock or the "0 left" line;
  2. edits and `chk` runs after the first edit;
  3. the at-limit share;
  4. solves, paired, on hard37 and then the pool.
  Keep the external 80 for confirmation only.
- **Prototype scope.** The helper was tested under local bash only, not inside the actor image. It still needs checking with the subprocess sandbox's path rewriting and the `run_command` uid.
