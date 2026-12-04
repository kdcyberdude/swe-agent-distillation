# Notes: small-model harness engineering (started 2026-11-24)

Status legend: [V] = verified against primary source in this session; [M] = from memory, not yet verified; [I] = our inference.

## 0. Inputs read (local)
- analysis_first_principles/REPORT.md: compaction keeps sys instr + last 3 tool pairs + summary of agent text only; compaction every 8-10 calls; 82-86% of post-compaction reads repeat; 25% of c005 episodes reach 190+ calls; 24/27 no-edit-at-188 make first edit after host 10-call warning, 12/24 pass. Compliance: prefix 98.7%, bans work, periodic 5-10%, event 6.4%, write-text 0%, notes 8-9%. Reviewer OK on 22/24 failed. Ceiling est 68-72/92.
- analysis_cross_model/REPORT.md: Sol vs Inkling; localization equal (call 2); first-touch->edit 6.5 vs 58; Sol `git status --short` first after compaction 107/117 vs Inkling 6%; c111 shell clock at START of stdout ignored (quoted 0.4% thoughts); host budget_warning at END quoted in 57/60. Candidates c114 (prompt), c115 (stderr EXIT-trap status line at end), c116 (+400 calls). Solve rate by first-edit call: 1-10 96%, 11-20 88%, 21-40 65%, 41-80 50%, 81-150 44%, 190+ 36%. Caution: within mixed tasks first-edit timing doesn't separate solved/failed.
- external_eval_runs/analysis/REPORT.md: 80 ext tasks, base 30/35, c005 35/36. Budget exhaustion main cause (43-49 failed eps); 40% at 190+ calls; c005 did not reduce it; 7 hidden-name tasks; (d) incomplete sibling fixes 10-11; reviewer OK on 28/30 wrong non-budget; submit_patch confusion (test edits stripped).
- reports/Agent harness optimization methods.md (earlier): covered Meta-Harness, AHE, GEPA/ACE, SWE-agent ACI ablations, SWE-smith repetition, Complexity Trap, R2E-Gym verifier, randomness/statistics. DO NOT REPEAT; extend.

## 1. Research log

### Overthinking / analysis paralysis — Cuadron et al. 2025, arXiv 2502.08235 [V]
- https://arxiv.org/html/2502.08235 . 4,018 SWE-bench Verified trajectories (OpenHands CodeAct). Three patterns: Analysis Paralysis (plans, little env progress), Rogue Actions (several dependent actions per turn after errors), Premature Disengagement (ends on own prediction w/o env validation).
- Overthinking score 0-10 by LLM judge (Sonnet 3.5) without outcome. Regression slope resolve vs score: reasoning -7.9 (R2 .89), non-reasoning -15.9 (R2 .84) -> non-reasoning models lose more per point.
- Smaller models overthink more (negative size correlation; Qwen2.5 family mean 5.0, DS-R1 distill family 6.7).
- Selection: o1 low effort 21.0%; Lowest-Overthinking@2 = 27.3% (+30% rel) at 43% lower cost than high effort (29.1%); @3 = 30.3%.
- Native function calling: o1 29.1 -> 47.7 and overthinking 2.43 -> 1.05 (comparability unclear).
- Relevance: Inkling's "Now I understand..." x7-9 per at-limit failure IS analysis paralysis. Selection by "env-interaction ratio" is a cheap trajectory-level signal; for us inside one episode -> push action, not thought.

### Budget Tracker / BATS — Liu et al. (Google) 2025, arXiv 2511.17006 [V]
- https://arxiv.org/html/2511.17006v1 . `<budget>` block appended AFTER EACH TOOL RESPONSE: "Query Budget Used: ## / Remaining: ##". Plus a one-time policy by regime: High >=70% remaining explore broadly; Medium 30-70% converge; Low 10-30% verify/finalize; Critical <10% answer.
- Gemini-2.5-Flash BrowseComp 9.7 -> 10.7, HLE-Search 14.7 -> 17.3; Sonnet-4 12.2->14.0, 20.5->23.0. Tracker at budget 10 matches ReAct at budget 100 with 31% lower cost. ReAct plateaus with more budget (premature termination; budget unused).
- Relevance [I]: exactly the "host warning at END of result works" finding. Their tracker is end-of-result + used/remaining + regime policy. Our c111 put it at START, wording "call 31 of 200" (slack). Implement via EXIT trap to stderr (c115) and add REGIME wording tied to budget fractions. Note BATS is for search agents with frontier models; under-use of budget is their failure, over-use (no commit) is ours -> regime policy must map to "edit by Medium".

### Manus context engineering blog (Ji, 2025) [V]
- https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
- todo.md rewritten each step = "reciting its objectives into the end of the context" vs lost-in-the-middle; ~50 tool calls/task.
- "Keep the wrong stuff in": failed actions in context shift the model away from repeating them.
- File system as restorable memory: drop content, keep the pointer (URL/path).
- "Don't get few-shotted": uniform action-observation history -> model imitates its own pattern -> drift/repetition. Fix = structured variation.
- [I] For us: after compaction, the context is sys + summary + LAST 3 TOOL PAIRS. If those 3 are reads, they act as 3 few-shot demonstrations of "read". This plausibly explains 86% re-read after compaction (Sol also 81%: harness-driven). Lever: make the retained pairs carry state (status line in every result) and make reads cheap/short.
- Caveat: Inkling ignores instructions to WRITE notes (0-9%), so todo.md recitation must be done BY THE SHELL (print state at end of each result), not by the model.

### Lost in the Middle (Liu et al. TACL 2024) [V via search summary]
- https://arxiv.org/abs/2307.03172 : U-shaped; best at beginning and end; query after docs ~ near-perfect on KV retrieval, small effect on QA. Later work: effect not always replicated; disappears near full window (arXiv 2508.07479). No direct small-model tool-result evidence found. Our own data (start-of-stdout line quoted 0.4%, end-of-result host field 57/60) is the strongest evidence for our model.

### Live-SWE-agent (Xia et al. 2025, arXiv 2511.13646) [V]
- https://arxiv.org/html/2511.13646 . Agent writes its own tools at runtime (edit tool with explicit success/failure; search capped at 20 matches skipping .git/__pycache__; diff checkers). Reflection message appended after every step.
- Strong models gain: Claude 4.5 Sonnet 62->76% (50-task subset); ablation no-creation 62, no-reflection 64.
- WEAK MODELS HURT: GPT-5-Nano 44 -> 14% (fails to understand tool creation, loops); GPT-5-Mini 60 -> 58% on subset (+3.2 on full 59.8->63.0).
- [I] For Inkling: do NOT ask the model to invent tools. Ship a fixed, pre-written helper (verbatim heredoc on call 1). Their tool designs give the spec: edit reports changed/not changed (sed -i silently no-ops), capped search, no .git.

### CodeMonkeys (Ehrlich et al. 2025, arXiv 2501.14723) [V]
- https://arxiv.org/html/2501.14723 . Separate TESTING state machine (writes standalone repro script, iterates on execution, no codebase context) from EDITING state machine (seeded with that test; test must fail before/pass after). History cleared between them.
- Selection: 10 tests x 10 edits majority vote -> top-3 -> selector model writes NEW distinguishing tests (<=10 iters).
- Coverage 69.8%; random 45.8%; selected 57.4% -> selection closes ~half of random-oracle gap. Model-selection w/o filtering < voting; with filtering > voting. Claude 3.5 Sonnet; ~$2.3k for 500 tasks.
- [I] Lesson for reviewers: verifier signal comes from EXECUTED tests written independently of the edit, and from DISTINGUISHING tests between candidates, not from reading a diff.

### S* (Li et al. 2025, arXiv 2502.14382) [V abstract only]
- Parallel+sequential scaling with selection by adaptively generated distinguishing inputs + execution. "a 3B model outperforms GPT-4o-mini"; R1-Distill-Qwen-32B 85.7% LCB. [I] Analog for us: reviewer must run the same input on HEAD (git stash) and on the patch and compare outputs (differential), which is what Sol's reviewer did.

### Self-correction limits [V abstracts]
- Tyen et al. ACL Findings 2024 (https://arxiv.org/abs/2311.08516): LLMs cannot FIND reasoning errors reliably, but CAN correct given the location. -> reviewer value is in locating (via execution), not judging.
- Zhang et al. 2024 "Small LMs need strong verifiers to self-correct" (https://arxiv.org/abs/2404.17140): <=13B models improve only with a strong (GPT-4) verifier deciding when to correct; weak self-verifier is the bottleneck.
- R2E-Gym (https://arxiv.org/abs/2504.07164): regression tests alone 42.9 -> 47.4; + generated tests 51.0 (hybrid). TestPrune (https://arxiv.org/abs/2510.18270): selected existing regression tests improve Agentless selection 9.4-12.9% rel.

### Anthropic think tool (2025) [V]
- https://www.anthropic.com/engineering/claude-think-tool . tau-bench airline: baseline .332/.370, think alone .404, think + optimized prompt WITH EXAMPLES .570-.584 (+54% rel). SWE-bench +1.6% avg. Instructions with examples in the system prompt beat putting them in the tool description.
- [I] Examples (worked reasoning) carry more than the tool; for Inkling, a short worked trajectory in the system prompt is the analog.

### OpenAI GPT-4.1 prompting guide (2025) [V]
- https://developers.openai.com/cookbook/examples/gpt4-1_prompting_guide
- 3 agentic reminders (persistence; use tools, don't guess; plan before each call) raised internal SWE-bench Verified ~20% (relative); explicit planning +4%; tools via API field vs injected +2%.
- Long context: instructions at BOTH beginning and end beat either alone. Conflicts -> model follows the one closer to the END.
- Examples: add examples demonstrating desired behavior AND restate the key behavior as a rule. Caps/incentives unnecessary.
- Caveat [I]: frontier model; "plan extensively" is the opposite of what Inkling needs (it already thinks 486 chars/call vs Sol 24).

### ACON (Kang et al. 2025, arXiv 2510.00615) [V]
- https://arxiv.org/html/2510.00615 . Compression guidelines for history/observation compressor, refined from contrastive pairs (succeeds w/o compression, fails with). Naive summarization: gpt-4.1 AppWorld 56.0 -> 43.5 (hard 39.7 -> 23.8); ACON 56.5. "losing a detail like a file path or an API parameter can derail the entire workflow".
- Small agent Qwen3-14B: AppWorld 25.6 -> 33.9 (+32% rel), 8-obj QA 0.158 -> 0.23 (+46%) with ACON (reduces distraction).
- [I] We cannot change the summarizer prompt (ADK default, no system prompt, text only). The only compressor input we control is the agent's text -> weak lever for Inkling (0.5% visible text). Durable state must live in (1) system instruction via output_key state, (2) workspace (git diff), (3) last-3 retained tool outputs.

### JetBrains blog on observation masking: 403 (not fetched). Complexity Trap already in earlier report.

### Step budget scaling [V]
- SWE-Dev (Wang et al. 2025, arXiv 2506.07636, Fig. 7): 32B 34.0% @30 rounds -> 36.6% @75; gains 30->45 >> 45->75; "Larger models benefit more significantly from extended iteration scaling". 7B gains smaller. (OpenHands-style scaffold, trained models.)
- SWE-smith (earlier report): >half of 32B unresolved ended at cost/step limits, often before any source edit.
- BATS: plain ReAct plateaus with more budget (premature stop) — for frontier. Our failure is the opposite (never commits), and the 10-call warning is the trigger; more calls just move the trigger (c113: 4 finished, 0 solved).
- [I] Budget only pays if commitment is early. 400 calls x 13-30 min/200 calls collides with 60-min wall-clock.
- SWE-Replay (arXiv 2601.22129): branch from archived intermediate states; -17.4% cost, +3.8% max. Needs multi-run host support: not in our surface.

### mini-swe-agent default config [V]
- https://github.com/SWE-agent/mini-swe-agent (config/default.yaml): one bash block per response with THOUGHT; workflow analyze -> repro script -> edit -> rerun -> edge cases -> submit. Observation: >10k chars -> warning to use head/tail/sed/grep or redirect to file, then HEAD 5k + TAIL 5k with elided count.
- [I] Our run_command cuts stdout at 5,000 (head). pytest summary/tracebacks live at the TAIL -> helper should route test output through `| tail -n 60` (or -q --tb=short) so the decisive part is not cut.

### Synapse trajectory-as-exemplar (Zheng et al. ICLR 2024, arXiv 2306.07863) [V abstract]
- Full abstracted trajectories as exemplars beat plan/MC exemplars: MiniWoB++ 99.2%; Mind2Web +56% rel step SR. No SWE evidence.
- SWE-agent includes a demonstration trajectory in its prompt; no isolated ablation number found (open question).

### Anthropic engineering blogs [V]
- Context engineering (https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents): "curate a set of diverse, canonical examples" instead of a laundry list of edge-case rules; "right altitude"; tool-result clearing = lightest compaction; structured note-taking (NOTES.md, todo); sub-agents return 1-2k-token summaries.
- Writing tools (https://www.anthropic.com/engineering/writing-tools-for-agents): truncate + "steer agents with helpful instructions"; concise mode ~1/3 tokens; search_logs returning relevant lines+context instead of read_logs; actionable errors instead of tracebacks.

### Thinking vs Doing / TTI (Shen et al. 2025, arXiv 2506.07976) [V]
- https://arxiv.org/html/2506.07976v2 . Gemma 3 12B, WebArena 62 tasks, h=30. CoT 23.8%. Prompt-only "check-again" after the agent signals completion ("You just signaled task completion. Let's pause and think again...") -> >=28%; agent changed its action ~25% of the time. Per-step "wait and think again" budget forcing plateaued ~26% (changed action 15%). Per-step best-of-n majority vote: most expensive, smallest gain.
- [I] For a small model: buy interaction (act->observe), not per-step thought. Matches our effort-0.99 null and Sol 24 vs Inkling 486 thought chars/call. A host-like "check-again" at submit time = something we can emulate: reviewer/agent_tool at submit, or the helper prints "re-check" text after submit attempts? (submit_patch is a host tool; cannot wrap). 

### IFScale (Jaroslawicz et al. 2025, arXiv 2507.11538) [V abstract]
- 500 keyword instructions; best frontier 68% at max density; size/reasoning determine degradation pattern; PRIMACY bias toward earlier instructions. [I] supports "fewer rules", put the one critical behaviour first in the prompt (and also at the end of tool results via the shell).

### Self-preference (Panickssery et al. NeurIPS 2024, arXiv 2404.13076) [V abstract]
- LLM evaluators score own outputs higher than humans do; linear correlation self-recognition <-> self-preference. [I] Inkling reviewing Inkling's diff, called with the author's own one-line claim, is the worst case (same model + author framing).

### Qwen3-Coder-30B-A3B (small MoE analogue) [V secondary]
- ~51.9% SWE-bench Verified with OpenHands (Nebius write-up, https://nebius.com/blog/posts/openhands-trajectories-with-qwen3-coder-480b); "struggled, causing tool formatting problems in OpenHands". Small MoE agents are harness-sensitive; trained on their own scaffold.

### Complexity Trap details (Lindenbauer et al. 2025, arXiv 2508.21433) [V]
- "context summaries act as a reinforcing signal, encouraging the agent to keep going"; LLM-Summary "mask[s] failure signals that would otherwise prompt earlier termination". Gemini 2.5 Flash 52 turns vs masking 44; Qwen3-Coder-480B +15%. Qwen3-32B: masking +13% length (exception). Masking window M=10, placeholder text. Hybrid +2.6 pts vs raw, -7%/-11% cost.
- [I] Inkling's 2,900-char summaries saying "still investigating" (81% restate env) are this reinforcing signal. We cannot change the summarizer -> counter-signal must come from the retained tool outputs (status line) and the system instruction.

### Personas (Zheng et al. 2024, arXiv 2311.10054) [V]: 162 personas, 2,410 questions, 4 families: no improvement; auto-picking a persona ~ random.
### PatchDiff (Wang, Pradel, Liu 2025, arXiv 2503.15223) [V]: 29.6% of plausible patches behave differently from ground truth; differential testing finds it; inflates resolve by 6.2 pts. -> differential (HEAD vs patch, or two candidates) is the discriminating check.
### AutoCodeRover (arXiv 2404.05427) [V]: AST-structured search APIs + SBFL; 19% Lite at $0.43. [I] structure-aware search = helper `grep -n` with def/class context (outline) instead of whole files.

### Local status
- c114 (10 result.json) and c115 (3) runs exist in meta_runs (in flight; not analysed here). c115 already implements a stderr EXIT-trap status line with countdown wording.

## 2. Synthesis (draft)
Our failure = Cuadron's "analysis paralysis", aggravated by a compactor whose summary is a "keep going" signal (Complexity Trap) and which can never record edits (summarizer blind to tool calls). Sources converge that: (a) state/budget must be recited at the END of recent context by the system, not by the model (BATS, Manus, GPT-4.1 conflict-at-end, our 57/60 vs 0.4%); (b) small models gain from interaction, not per-step thinking (TTI, overthinking slope, our e99 null); (c) small models cannot do meta-work (Live-SWE-agent nano 44->14; our notes/spec 0-9%) -> ship fixed helpers; (d) verifiers need execution + independence (CodeMonkeys, S*, R2E-Gym, Tyen, self-preference); (e) examples > rules (think-tool +54%, Anthropic, IFScale primacy/density, personas null); (f) more steps give diminishing returns, bigger models gain more (SWE-Dev).
Ranked recs drafted in report.

## 3. Helper prototype (tested under local bash in scratchpad, NOT in actor image)
Tested: countdown, lock after 25 commands with no tracked change, heredoc `cat > f <<X` still allowed when locked, `sed -i` allowed, unlock after edit, chk PASS/FAIL recorded and recited, py_compile error shown, re-lock after git checkout. ~2,000 chars -> too big for the 4,000-char prompt together with the rest; needs a setup stage/child or trimming.
Bugs found while testing: trap must use `command sed/head/cat` (else the lock fires inside the trap); `case " $* "` needed so `sed -i ...` as first arg matches.
```bash
cd /workspace
n=$(($(cat /tmp/n 2>/dev/null)+1)); echo $n > /tmp/n
chk(){ for f in $(git diff --name-only -- '*.py'); do python -m py_compile "$f" 2>&1|command tail -3; done
[ -f /tmp/repro.py ] && timeout 120 python /tmp/repro.py 2>&1|command tail -n 20; r=${PIPESTATUS[0]}
[ $# -gt 0 ] && { timeout 250 python -m pytest -q -x "$@" 2>&1|command tail -n 25; r=${PIPESTATUS[0]}; }
echo "$n $([ "$r" = 0 ] && echo PASS || echo FAIL)" > /tmp/chk; }
if [ $n -ge 25 ] && [ -z "$(git status --short --untracked-files=no)" ]; then
for c in grep sed cat head tail find; do eval "$c(){ [ \$# -eq 0 ] && { command $c; return; }; case \" \$* \" in *' -i'*) command $c \"\$@\";; *) echo '[reading is locked: $n commands, no file changed. Edit the code you suspect now; git checkout FILE undoes it]' >&2; return 1;; esac; }"; done; fi
trap 'c=$(git diff --shortstat);k=$(command cat /tmp/chk 2>/dev/null)
if [ -n "$c" ]; then s="changed: $(git diff --name-only|command head -3|tr "\n" " ")($c) | last chk: ${k:-none}"; [ "${k#* }" = PASS ] && p="fix siblings, then reviewer, submit" || p="run chk, fix, repeat"
elif [ $n -lt 25 ]; then s="nothing changed"; p="$((25-n)) search commands left"; else s="nothing changed"; p="0 search commands left: edit now"; fi
echo "[command $n/200 | $s | $p]" >&2' EXIT
```

## 4. Done
Final report written: reports/Small model harness engineering.md (8 ranked recs, avoid list, failure section). Not done: S* full-paper numbers, SWE-agent demonstration ablation (not found), JetBrains blog (403), Kimi-Dev/Devstral harness details (not needed for ranking).
