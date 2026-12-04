# Distilling tool-using / SWE agents into small models: teacher-style vs. student-ability mismatch and the cheapest proven fixes

Research date: 2026-11-29. Options referred to throughout: (A) fine-tune the teacher toward the student's style, (B) prompt/condition the teacher, (C) filter or compress teacher trajectories, (D) train the student on its own successes, (E) DAgger-style teacher corrections at the student's states.

Reading note: numbers were extracted from arXiv HTML pages through an automated page reader; several pages were cut off before their appendices. Internal inconsistencies inside a paper are flagged where seen. Scores across papers use different scaffolds, step limits and context sizes and are not directly comparable.

## 1. SWE-agent distillation results (student sizes, trajectory counts, teachers, gains; students of 8B or smaller; reported failures)

### Takeaway
Teacher-trajectory fine-tuning works at every size tested down to 1.7B: published 4B students reach 23-43% on SWE-bench Verified and 7-8B students 11-53%, with the score driven mostly by data volume (hundreds -> hundreds of thousands of trajectories) and data cleaning. No paper reports a small SWE student that fails to gain from teacher trajectories, but several report smaller gains, earlier saturation, loops and context overflow in small students, and one reports that unfiltered teacher-rollout SFT lowered an already-strong 9B student.

### Cited Findings

Students of 7-8B
- SWE-Gym (OpenHands scaffold, 491 successful trajectories from gpt-4o and claude-3-5-sonnet, Qwen-2.5-Coder students): Verified 7B 1.8 -> 10.6, 14B 4.0 -> 16.4, 32B 7.0 -> 20.6. The same data gives the 7B +8.8 and the 32B +13.6. 7B stuck-in-loop rate fell 39.6% -> 21.0% and empty-patch 45.8% -> 33.8%. — [SWE-Gym](https://arxiv.org/abs/2412.21139)
- SWE-smith (SWE-agent scaffold, Claude 3.7 Sonnet teacher): SWE-agent-LM-32B 40.2% Verified from 5,016 trajectories; 32B on 500 trajectories 28.2%; SWE-agent-LM-7B 15.2% Verified / 11.7% Lite from 2k trajectories. — [SWE-smith](https://arxiv.org/abs/2504.21798)
- R2E-Gym (3,321 successful Sonnet-3.5 trajectories, max 40 steps, trained at 20K context): Verified 7B 19.0, 14B 26.8, 32B 34.4. — [R2E-Gym](https://arxiv.org/abs/2504.07164)
- SWE-Dev: 7B 23.4%, 32B 36.6% Verified. — [SWE-Dev](https://arxiv.org/abs/2506.07636)
- SERA (SWE-agent scaffold, teacher GLM-4.6 or GLM-4.5-Air, Qwen3 students): SERA-8B 31.7% (±0.9) with GLM-4.6 and 31.7% (±0.4) with GLM-4.5-Air at 32K context; SERA-32B 49.5% at 32K / 54.2% at 64K. — [SERA](https://arxiv.org/abs/2601.20789)
- Klear-AgentForge-8B (Qwen3-8B, mini-swe-agent-plus scaffold, ~66,000 SWE SFT examples from 12,000 SWE-smith problems, ~2.4B tokens of SFT data over all domains): 38.2% after SFT, 39.4% after RL; base Qwen3-8B 8.0-9.8%. — [Klear-AgentForge](https://arxiv.org/abs/2511.05951)
- SWE-Lego-Qwen3-8B (OpenHands scaffold, teacher Qwen3-Coder-480B, ~18k trajectories = 14.1k resolved + 4.0k semi-resolved): 42.2% Verified with SFT only (44.4% if git-history leakage is not blocked), 49.6% with a verifier at 16 samples; base Qwen3-8B 7.6%. 32B: 52.6%. — [SWE-Lego](https://arxiv.org/abs/2601.01426)
- SWE-Zero -> SWE-Hero (NVIDIA; OpenHands; teacher Qwen3-Coder-480B; 300k execution-free + 13.2k execution-based trajectories; Qwen2.5-Coder students): 7B 46.8% -> 52.7%, 14B 60.8%, 32B 62.2% Verified. Its comparison table for the 7-8B class lists SWE-Gym 10.6, R2E-Gym 19.0, SWE-Mirror-LM 22.8, SWE-Dev 23.4, SERA-8B 31.7, SWE-Lego-Qwen3-8B 42.2. — [SWE-Zero to SWE-Hero](https://arxiv.org/abs/2604.01496)
- OEC-SWE-7B (Qwen2.5-Coder-7B; expert SWE-agent-LM-32B): 20.8% Verified / 17% Lite vs. 15.2% / 11.7% for SWE-agent-LM-7B; the paper cites SkyRL-Agent-7B-v0 at 14.6%. — [On-policy Expert Corrections](https://arxiv.org/abs/2512.14895)
- "Revisiting DAgger" (OpenHands, teacher Qwen3-Coder-30B-A3B, 684 rejection-sampled teacher trajectories for SFT, 466 Verified tasks): Qwen3-8B base 7.7, GRPO 8.2, SFT 23.4, on-policy distillation 26.2, DAgger-style 29.8. — [Revisiting DAgger in the Era of LLM-Agents](https://arxiv.org/abs/2605.12913)

Students of 4B or smaller (repository-level bug fixing)
- mini-coder (mini-swe-agent bash-only scaffold; teacher Qwen3-Coder-30B-A3B at 33.2% pass@1; 400k trajectories, ~5.5B tokens, on SWE-smith tasks): Qwen3-4B-Instruct 4.0 -> 26.8 pass@1 (60.2 pass@100); Qwen3-1.7B -> 18.6 pass@1 (50.4 pass@100). The 4B student reaches 81% of its teacher's pass@1. Whether trajectories were filtered for success, and any step or context limit, is not stated. — [mini-coder blog](https://rdolmedo.github.io/blogs/minicoder.html)
- "Revisiting DAgger": Qwen3-4B base 11.2, GRPO 11.6, SFT on 684 teacher trajectories 22.9, on-policy distillation 23.4, AggreVaTe-style 24.5, DAgger-style 27.3. — [Revisiting DAgger](https://arxiv.org/abs/2605.12913)
- SWE-Master (R2E-Gym scaffold; teachers MiniMax-M2 and GLM-4.6): Qwen3-4B-Instruct 27.6% after SFT, 33.4% after RL. — [SWE-Master](https://arxiv.org/abs/2602.03411)
- SWE-TRACE (mini-SWE-agent; teachers Claude and MiniMax 2.5; 60K instances): Qwen3-4B standard SFT 33.6, "cascaded" (compressed-trajectory) SFT 37.8, +RL 38.9, +test-time search 40.7. — [SWE-TRACE](https://arxiv.org/abs/2604.14820)
- SWE-MeM (learned `compress` memory tool): Qwen3-4B ReAct baseline 5.2% at 32K context / 7.0% at 128K; after SFT 41.6%, after SFT+RL 43.4% at 32K. — [SWE-MeM](https://arxiv.org/abs/2606.28434)
- A self-reported, unverified community model card: Qwen3.5-4B base 44.8% -> raw rejection-sampled SFT 51.0% -> refined SFT 55.0% (275/500) from 2,784 training trajectories on mini-SWE-agent. — [qwen3.5-4b-swebench-sft card](https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft)

Larger open students, for scale
- Devstral-Small (24B): 46.8% Verified; trained from OpenHands rollouts in SWE-Gym environments, then "additional rounds of rollouts with the finetuned model" and policy optimisation; trajectory counts and ablations not reported. — [Devstral paper](https://arxiv.org/abs/2509.25193)
- OpenHands LM 32B: 37.2% Verified, trained on OpenHands' own rollouts with the SWE-Gym framework; no 7B variant with a published score was found. — [OpenHands LM card](https://huggingface.co/OpenHands/openhands-lm-32b-v0.1)
- Skywork-SWE-32B: 38.0% from 8,000+ validated trajectories, "no signs of saturation". — [Skywork-SWE](https://arxiv.org/abs/2506.19290)
- Nebius RL without a teacher: Qwen2.5-72B 11% -> 20% (rejection fine-tuning) -> 39% (RL). — [Golubev et al.](https://arxiv.org/abs/2508.03501)

Reports of small students benefiting less or being hurt
- R2E-Gym: "the rate of improvement diminishes or even plateaus for smaller models"; the 14B curve saturates near 800 trajectories while 32B keeps improving. — [R2E-Gym](https://arxiv.org/abs/2504.07164)
- SERA: the 8B student scores the same (31.7%) with the stronger or the weaker teacher; "the benefits of strong teacher models primarily emerge in high compute regimes". — [SERA](https://arxiv.org/abs/2601.20789)
- SWE-OPD: "Teacher Rollout Distillation" (unfiltered SFT on Qwen3.6-27B rollouts, 5K tasks) lowered a Qwen3.5-9B student on all three benchmarks: Verified 57.9 -> 54.8, Pro 35.9 -> 34.5, Multilingual 43.0 -> 40.5. The authors note rejection-sampled SFT "would provide a stronger off-policy baseline" and did not run it. — [SWE-OPD](https://arxiv.org/abs/2611.21020)
- Klear: giving the same SFT data to a deep-thinking 8B base (DeepSeek-distill-Qwen3-8B) caused "a significant performance drop across all evaluation benchmarks" because the model "generates excessively long thinking trajectories before a tool call action". — [Klear-AgentForge](https://arxiv.org/abs/2511.05951)
- GRPO alone barely moves 4B/8B students from base (11.2 -> 11.6; 7.7 -> 8.2). — [Revisiting DAgger](https://arxiv.org/abs/2605.12913)
- SWE-smith's fine-tuned 32B student loops: over 25% of its trajectories contain a repetitive sequence of length >= 10 (under 4% for Claude 3.7), and 53% of its failures hit cost/call/runtime limits. — [SWE-smith](https://arxiv.org/abs/2504.21798)

### Inferences
- For <=4B students on repository-level bug fixing, evidence exists and is positive: every report found (four papers, one blog, one model card) shows a gain from teacher-trajectory SFT: 12 to 36 points where a Qwen3-4B base score is given (the 36 includes a learned memory tool), and 6 to 10 points on the stronger Qwen3.5-4B base. The earlier picture ("nothing below 7B") is out of date as of 2025-09.
- Volume dominates across reports: 491 -> 10.6 (7B), 2k -> 15.2, 3.3k -> 19.0, 18k -> 42.2 (8B), 313k -> 52.7 (7B). The base model also changes across these, so the trend is confounded.
- Every <=4B result uses a Qwen3 / Qwen3.5 student. None of the sources found uses another family for a <=4B SWE student.
- A strong teacher is not required: a 30B open teacher at 33.2% lifts a 4B student to 26.8%, and SERA's 8B result does not change with teacher strength.

### Gaps
- No source found reports a null or negative result for teacher-trajectory SFT on a <=4B SWE student; equally, none reports a controlled study of *which* teacher trajectories a <=4B student learns from best, except SWE-TRACE's compression ablation.
- No SWE result found for students below 1.7B.
- Nemotron-CORTEXA and DeepSWE were not checked at the source; DeepSWE (42.2%) appears only via the SWE-Zero/Hero comparison table.
- Whether SWE-Zero/Hero's 7B 52.7% blocks git-history leakage (which SWE-Lego measured at +2.2 points for its 8B) was not verified.
- mini-coder: the Hugging Face card and the blog describe the recipe slightly differently; success filtering is unstated.

## 2. Agent distillation into small models outside SWE: which data design choices mattered

### Takeaway
The repeatedly measured levers are: train on full reason-act trajectories rather than answers, match the student's native chat/tool format, condition the teacher's first thought, mask or filter erroneous steps, and add enough examples (small models need more to learn the format at all). Gains from each single design choice are small (1-4 points); nothing here replaces data volume.

### Cited Findings
- Kang et al. (teacher Qwen2.5-32B; students Qwen2.5 0.5B/1.5B/3B/7B; ~2,000 correct teacher trajectories, max 5 steps): agent distillation beats CoT distillation at every size (avg over 8 tasks: 0.5B 19.24 vs 13.64; 1.5B 28.06 vs 21.28; 3B 33.60 vs 27.72; 7B 39.85 vs 33.54). Prompting alone fails for the smallest (0.5B agent: 1.80). — [Kang et al. 2025](https://arxiv.org/abs/2505.17612)
- Kang et al., first-thought prefix: the teacher's first agent thought is started with the first step of its own CoT answer; the student does not use it at inference. Gain: 7B +2.41, 3B +0.89, 1.5B +1.05, 0.5B +0.75. For the 3B on MATH500, naive agent distillation hurt most difficulty levels while prefixed trajectories improved Levels 4-5. The prefix "can sometimes degrade performance" by pushing the model to state facts instead of calling tools. — [Kang et al. 2025](https://arxiv.org/abs/2505.17612)
- Kang et al., self-consistent action generation (8 samples per step, drop invalid code, majority vote on observations): 7B +2.01, 3B -0.10, 1.5B +2.23, 0.5B +0.77; an inference-time fix, not a data fix. The paper states agent distillation "does not directly improve their core reasoning abilities". — [Kang et al. 2025](https://arxiv.org/abs/2505.17612)
- Agent-FLAN (Llama2-7B/13B/70B): converting ReAct "Thought-Action-ActionInput" templates into ordinary multi-turn chat gave +3.1 on T-Eval and +2.5 on HotpotQA; overall +3.5% over AgentTuning; negative samples cut hallucinated tool use. "Most agent training data is entangled with both format following and general reasoning." — [Agent-FLAN](https://arxiv.org/abs/2403.12881)
- FireAct: Llama-2-7B with 500 GPT-4 trajectories, HotpotQA EM 14.8 -> 26.2 (+77%); "weaker LMs benefit more from fine-tuning"; "Llama models cannot even learn the ReAct format using 100 or 200 samples"; mixing ReAct with CoT trajectories cut GPT-3.5's average turns 3.2 -> 2.7 and raised EM 39.4 -> 41.0 but "hurts for CodeLlama models". — [FireAct](https://arxiv.org/abs/2310.05915)
- Structured Agent Distillation (students 120M-760M GPT-2-class and 1.3B-7B): separate losses for reasoning and action spans plus a curriculum sorted by reasoning length, action length and teacher entropy gave +4.2 to +4.6 success on ALFWorld over token-level distillation and shorter episodes (e.g. 7.1 vs 7.8 steps at 340M). The curriculum ablation is in an appendix not read. — [Structured Agent Distillation](https://arxiv.org/abs/2505.13820)
- TinyAgent: 80K GPT-4-Turbo-generated function-calling plans (cost ~$500), sanity-checked; TinyLlama-1.1B 12.71% -> 78.89% and a 7B 41.25% -> 83.09% (GPT-4-Turbo 79.08%); cutting the tool list in the prompt by retrieval (2,762 -> 1,397 tokens) raised them to 80.06% / 84.95%. — [TinyAgent](https://arxiv.org/abs/2409.00608)
- ToolACE: an 8B model trained on synthesised, dual-verified function-calling dialogs over 26,507 APIs "rivals the latest GPT-4 models" on BFCL (abstract claim; no numbers read). — [ToolACE](https://arxiv.org/abs/2409.00920)
- AgentTuning: AgentLM 7B/13B/70B from Llama 2, trajectories mixed with general instruction data; AgentLM-70B "comparable to GPT-3.5-turbo on unseen agent tasks". — [AgentTuning](https://arxiv.org/abs/2310.12823)
- Agent Lumos: modular planning/grounding training on annotations converted from ground-truth rationales; beats integrated training and CoT-trained agents (abstract; numbers not read). — [Agent Lumos](https://arxiv.org/abs/2311.05657)
- xLAM: 1B to 8x22B action models from a unify/augment/synthesise data pipeline; first on BFCL at release (abstract; small-model numbers not read). — [xLAM](https://arxiv.org/abs/2409.03215)
- SWE-side equivalents: step-level error masking (no loss on assistant steps that produced a terminal error, kept in context) gave +2.0 (8B) and +2.2 (32B) in SWE-Lego; removing reasoning from trajectories cost 34.4 -> 30.4 in R2E-Gym and 41.0 -> 23.0 in SERA ("high-quality reasoning traces are essential"). — [SWE-Lego](https://arxiv.org/abs/2601.01426); [R2E-Gym](https://arxiv.org/abs/2504.07164); [SERA](https://arxiv.org/abs/2601.20789)
- A student SFT-distilled from Claude 3.7 "inherits the teacher's full action vocabulary and shows concentrated entropy" (0.41 bits lower action entropy; teacher-student divergence about half that of other model pairs). — [Agent trajectories as programs](https://arxiv.org/abs/2606.16988)

### Inferences
- The student copies the teacher's tool habits wholesale under SFT (action-vocabulary inheritance), so any teacher habit the student executes badly is transferred too. This is the mechanism behind the mismatch problem; the fixes that were measured act on the data (masking, format conversion, prefixing), not on the teacher's weights.
- Format alignment to the student's native template is cheap and proven (+2.5 to +3.1); it belongs with option B/C and costs no teacher compute.

### Gaps
- No paper found that varies trajectory length or teacher reasoning length for a tool-using small student while holding everything else fixed (Kang et al. report no step-count analysis; max 5 steps).
- Lumos, xLAM, ToolACE, AgentTuning were read at abstract level only; their per-size data ablations are not captured here.

## 3. Trajectory style and length: do shorter, simpler, student-format trajectories train small agents better?

### Takeaway
Yes for reasoning length in <=3B models (measured on math, not agents), and yes for removing wasted steps from agent trajectories (+4.2 points at 4B). Not proven for "keep only short teacher episodes": the two SWE papers that tested short-biased selection found it roughly neutral or worse than keeping long episodes in a controlled way.

### Cited Findings
- "Small Model Learnability Gap": students <=3B do worse with long CoT than short CoT (Qwen2.5-0.5B 14.8 vs 19.5; 1.5B 27.0 vs 34.2; 3B 40.3 vs 43.4), while 7B (+1.7), 14B (+4.9), 32B (+13.7) do better with long. Small students also do better with a small teacher's CoT (0.5B: 16.9 large-teacher vs 20.4 small-teacher); 7B gains +6.6 from the large teacher. — [Li et al. 2025](https://arxiv.org/abs/2502.12143)
- Same paper, Mix Distillation: 1 part long to 4 parts short CoT gives Qwen2.5-3B 45.9 (long only 40.3, short only 43.4); mixing large- and small-teacher CoT gives 45.8 (39.7 / 39.4 alone). Long CoT averages 3,385 tokens, short 576. The shifted tokens are stylistic ("wait", "But", "Let"); "One contributing factor ... is the distribution mismatch between student and teacher." — [Li et al. 2025](https://arxiv.org/abs/2502.12143)
- SWE-TRACE: scoring candidate teacher steps with an oracle and a "second compression pass to remove low-utility actions" raised Qwen3-4B from 33.6 (standard SFT) to 37.8 and the 30B from 56.4 to 59.2, while student episodes shortened 74 -> 66 steps (-10.8%) and tokens fell 21.5%. — [SWE-TRACE](https://arxiv.org/abs/2604.14820)
- SWE-Gym (7B, MoatlessTools): capping trajectories per task and "preferring fewer" model rounds: cap 1 (36 trajectories) 9.0%, cap 2 (62) 9.7%, cap 3 (82) 7.7%, no cap (172) 9.3%; the stated reason for capping is that using all successes biases toward easy tasks. Differences are within about 2 points on 300 tasks. — [SWE-Gym](https://arxiv.org/abs/2412.21139)
- SWE-smith: instances repeatedly solved across runs ("easier" trajectories) degrade performance; capped at 3 per instance. No strong correlation between task difficulty and student performance (7B: 12.4 / 10.8 / 13.6 / 12.2 across difficulty bins). — [SWE-smith](https://arxiv.org/abs/2504.21798)
- SERA (32B, 32K training context): trajectories that fully fit in 32K scored 40.60%; including longer ones truncated in order of truncation ratio scored 43.00%; random truncation 37.47%. 23-25% of trajectories exceed 32K. — [SERA](https://arxiv.org/abs/2601.20789)
- SWE-Master: keeping only issues with both successful and failed rollouts raised 32B SFT 54.2 -> 57.8; trajectories over 80K tokens or 100 turns (5% of resolved) were dropped; resolve rate falls as turns rise in both data and evaluation. — [SWE-Master](https://arxiv.org/abs/2602.03411)
- SWE-Lego: turn count correlates with failure (r = -0.95); a curriculum ordered by turns (0-50, 50-70, 70-100) adds +0.4 (8B) / +0.8 (32B); removing low-quality trajectories 40.4 -> 41.0; adding semi-resolved trajectories 41.0 -> 42.2. — [SWE-Lego](https://arxiv.org/abs/2601.01426)
- OEC: removing trajectories with repeated actions (8.46% of the 7B set, 3.63% of the 32B set) is necessary: without that filter 7B falls 17% -> 11% (Lite) and 32B 40% -> 36.4% (Verified). Unit-test success alone is "not enough to guarantee high-quality training trajectories". — [OEC](https://arxiv.org/abs/2512.14895)
- Context limits: for DAgger-trained 4B/8B students, context overflow is 57.5% of no-submission failures at a 64K limit. — [Revisiting DAgger](https://arxiv.org/abs/2605.12913)
- Summarisation in training data: SWE-MeM trains the agent to call `compress` on a chosen span; 4B at 32K goes 5.2% (plain ReAct) -> 41.6% (SFT) -> 43.4% (SFT+RL), and removing the tool from the trained 4B with a 256K window gives 37.6%. Selective-span compression beats full-trajectory summarisation (30B: 60.2 vs 57.6) and threshold-triggered compression (57.4). — [SWE-MeM](https://arxiv.org/abs/2606.28434)
- Devstral: at inference, 30 turns gives 36.8% and 50 or 100 turns 46.8%. — [Devstral paper](https://arxiv.org/abs/2509.25193)
- Tool design changes episode length at the source: adding a string-replace edit tool to mini-swe-agent cut Claude Sonnet 4's average turns 79.1 -> 67.3 and raised its score 64.9% -> 67.0%. — [Klear-AgentForge](https://arxiv.org/abs/2511.05951)

### Inferences
- Removing useless steps inside teacher episodes (SWE-TRACE, +4.2 at 4B) and removing looping or always-solved episodes (OEC, SWE-Master, SWE-smith) are proven. Selecting only short episodes is not: SWE-Gym's result is inside noise and SERA's short-only set lost 2.4 points to a set that kept long episodes.
- The short-reasoning result for <=3B models is from single-turn math; the nearest agent evidence is Klear's long-thinking 8B base collapsing on the same data. Both point the same way: keep per-turn reasoning short for a 4B-class student.
- For a student that fails mainly by running out of context, teaching it to compress (SWE-MeM) is the largest single reported effect at 4B.

### Gaps
- No controlled ablation found of teacher episode length (in tool calls) as a selection rule for a <=4B student.
- No SWE paper found that mixes long and short teacher episodes in a tuned ratio the way Mix Distillation does for CoT.
- SWE-MeM: the fetched text says task rollouts come from "the base model being fine-tuned" and not a stronger teacher; which model produced the rollouts for the 4B student (itself at 5.2%, or the 30B) was not verified.

## 4. Self-improvement on the student's own successes (option D)

### Takeaway
Training on the student's own test-passing episodes, with no other change, gives 0 to +3 points and has been measured to hurt badly (15.3 -> 8.7) because passing episodes still contain the student's loops. It works when something lifts the student above its own level first: a hint, a filter for repetition, or RL with a proper objective.

### Cited Findings
- SWE-Gym, OpenHands: adding 868 on-policy successes of the fine-tuned 32B to the 491 teacher trajectories dropped Lite 15.3% -> 8.7%, "suggesting that self-improvement is not yet working". — [SWE-Gym](https://arxiv.org/abs/2412.21139)
- SWE-Gym, MoatlessTools, iterated rejection sampling on own trajectories: 7B 7.0 -> 9.0 -> 10.0; 32B 19.0 -> 19.7 -> 19.7. — [SWE-Gym](https://arxiv.org/abs/2412.21139)
- OEC: training on student successes "can significantly degrade the model's performance"; 7B on-policy data gave "little (if any) improvement" and 32B on-policy fine-tuning "severely decreased" performance, because looping sequences that still pass tests "overfit to and reinforce such negative behavior". — [OEC](https://arxiv.org/abs/2512.14895)
- Hindsight Hint Distillation (Qwen2.5-72B at 43.0 base): naive rejection fine-tuning on own successes 44.0 (+1.0); the same loop where a one-sentence hint (written by DeepSeek-V3 from the failed attempt and the gold patch) is given at the start of a re-rollout reaches 51.2 (+8.2). Mid-trajectory hint injection reaches only 47.2. — [Hindsight Hint Distillation](https://arxiv.org/abs/2605.11556)
- Nebius: Qwen2.5-72B rejection fine-tuning on own successes 11% -> 20%; RL then reaches 39%. — [Golubev et al.](https://arxiv.org/abs/2508.03501)
- Devstral adds rounds of the fine-tuned model's own rollouts with stricter filters after an initial supervised stage (no ablation). — [Devstral paper](https://arxiv.org/abs/2509.25193)
- Web agents: fine-tuning on the model's own filtered synthetic trajectories gave a 31% relative gain in WebArena completion. — [Patel et al. 2024](https://arxiv.org/abs/2405.20309)
- WebRL (curriculum RL, not plain self-cloning): Llama-3.1-8B 4.8% -> 42.4% on WebArena-Lite. — [WebRL](https://arxiv.org/abs/2411.02337)
- RLEF: RL on execution feedback improves 8B and 70B code models and cuts samples needed "by an order of magnitude" (abstract). — [RLEF](https://arxiv.org/abs/2410.02089)
- SWE-Master: RL on top of SFT, Qwen3-4B 27.6 -> 33.4 (+5.8); Klear 8B 38.2 -> 39.4 (+1.2); SWE-TRACE 4B 37.8 -> 38.9 (+1.1). — [SWE-Master](https://arxiv.org/abs/2602.03411); [Klear-AgentForge](https://arxiv.org/abs/2511.05951); [SWE-TRACE](https://arxiv.org/abs/2604.14820)
- Even SFT on a model's own samples (zero expected KL) degraded a held-out skill at any practical learning rate. — [Thinking Machines, On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- The qwen3.5-4b card reports raw rejection-sampled SFT 51.0 vs refined (step-masked, length-ordered) SFT 55.0, on teacher trajectories. — [model card](https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft)

### Inferences
- Plain self-cloning selects for what the student already does, including its bad habits; the measured gain is at most a few points and the measured downside is large. A repetition filter is the minimum requirement.
- The cheapest version that worked is HHD: same student, same episodes, one hint sentence from a stronger model at the start. It was shown only at 72B/106B scale.

### Gaps
- No self-improvement result found for a <=4B SWE student that isolates own-success cloning from RL.
- HHD has no small-model run.

## 5. DAgger and on-policy corrections (option E) versus plain SFT on teacher trajectories

### Takeaway
On-policy teacher supervision beats plain SFT in every agent comparison found, by 3-6 points on SWE-bench Verified at 4B-9B, at a cost of a few thousand student rollouts. Two measured limits: the teacher is markedly worse when continuing from student states, and fully student-driven data is the weakest variant on its own.

### Cited Findings
- "Revisiting DAgger" (teacher Qwen3-Coder-30B; 5 iterations x 512 tasks; teacher controls each turn with probability decaying 1.0 -> 0.6; teacher labels every visited state): Qwen3-4B SFT 22.9 -> on-policy distillation 23.4 -> DAgger-style 27.3; Qwen3-8B 23.4 -> 26.2 -> 29.8. On-policy distillation suffers a cold start: "early rollouts from weak students often fail prematurely, especially with long horizon tasks." — [Revisiting DAgger](https://arxiv.org/abs/2605.12913)
- OEC (student starts, expert takes over at a turn drawn from U(0,30); history rewritten into the expert's prompt and tool format; loss only on the expert part; keep only test-passing, non-repetitive episodes): 32B 961 OEC + 961 BC resolves 4.6 points more than 2,000 BC; 961 OEC + 2,000 BC = 40.0% vs 36.0% for 3,000 BC; abstract reports 14% (7B) and 13% (32B) relative gains over imitation learning. Without masking the student part, 32B gets 31.8% (no gain over the 31.2% start). Later switch points help more (31.0 / 32.4 / 32.6 for switch ranges 0-6 / 7-15 / 16-30). — [OEC](https://arxiv.org/abs/2512.14895)
- OEC covariate-shift measurement: distance between student and expert state distributions "sharply increases until turn 30, and then steadily continues to rise". — [OEC](https://arxiv.org/abs/2512.14895)
- SWE-OPD (student Qwen3.5-9B, teacher Qwen3.6-27B, 5K tasks, one rollout each, one epoch, no success filtering): Verified 57.9 -> 60.5 (reverse KL) / 61.7 (sampled-token), vs 54.8 for unfiltered teacher-rollout SFT and 59.2 for RL. An offline variant (rollouts from the initial student, teacher scores cached once) reaches 60.2-63.7. Reverse KL collapsed into "severe repetition despite a steadily decreasing loss" for a GLM-4.5-Air student. — [SWE-OPD](https://arxiv.org/abs/2611.21020)
- "Beyond On-Policy vs. Off-Policy" (Qwen3-8B/14B, four agent benchmarks): student history + teacher-written action (ST) is best alone in 10 of 12 settings; fully student-driven (SS) is worst in all; SS trails ST by 10.2 points for 8B vs 7.7 for 14B ("greater sensitivity of the smaller model to student-generated prefixes"). A mixture of all four beats ST alone by 0.5-3.3 points; teacher-heavy first, student-heavy later is the best schedule. Keeping half of the student's operation as prefix drops the teacher's appropriateness 80.2% -> 56.2% (8B). — [Gao et al. 2026](https://arxiv.org/abs/2610.31918)
- SCoRe (student Qwen2.5-7B, teacher Qwen2.5-72B; teacher replaces only the student's first wrong step): BC 43.0 -> correction SFT 46.1 -> with RL from the corrected prefix 52.3 (teacher 51.1) on 8 reasoning benchmarks; 811-1,260 teacher tokens per intervention. — [Student-Centered Distillation](https://arxiv.org/abs/2509.14257)
- Thinking Machines (Qwen3-8B student, Qwen3-32B teacher, math): 150 steps (~77K prompts) of on-policy distillation from a 400K-prompt SFT start reach 70% AIME'24, matching the extrapolated 2M-prompt SFT at 9-30x lower cost; the Qwen3 report's figures are 74.4% at 1,800 GPU-hours for on-policy distillation vs 67.6% at 17,920 GPU-hours for RL. Off-policy SFT can teach "the teacher's style and confidence but not necessarily its factual accuracy". No multi-turn agent experiment. — [Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)
- GKD: training the student on its own outputs with teacher feedback addresses the train-inference mismatch, and allows other divergences "when the student lacks the expressivity to mimic the teacher's distribution" (summarisation, translation, arithmetic; ICLR 2024). — [Agarwal et al.](https://arxiv.org/abs/2306.13649)
- Teacher reliability on student prefixes (math): a Qwen3-4B teacher scores 60.99% from scratch, 28.91% when continuing from 50% of a student rollout, 22.36% from 90%. — [SPTA](https://arxiv.org/abs/2611.03133)
- Late positions carry weak signal: the teacher's per-position perplexity rises along student rollouts; supervising a 1,024-token prefix gives 40.1 vs 38.3 for 2,048 (1.7B student), and adaptive windows cut cost up to 4.1x. — [ADWIN](https://arxiv.org/abs/2605.28396)
- Per-token teacher scoring on a failed student prefix "induces a bimodal teacher mixture and fragmented gradients"; having the teacher rewrite the student's own rollout and distilling on that gives +2.08 (4B, separate 8B teacher) over plain on-policy distillation on math, and the rewrites are shorter. — [Trajectory-Refined Distillation](https://arxiv.org/abs/2606.08432)
- Persistent Teacher Anchoring (Qwen3-1.7B student, 32B teacher, retrieval tool use): the student proposes, the teacher replaces the first token outside its top-3 and the rest is regenerated; +2.5 best@4 over on-policy distillation under the same RL budget; 90.5% of committed tokens remain the student's. — [PTA](https://arxiv.org/abs/2609.04773)

### Inferences
- The variant with the most support is "student history, teacher writes the next action(s), loss only on teacher text, keep verified successes" (OEC, ST, SCoRe, DAgger-style). It is also the variant least exposed to the teacher-unreliability problem, because the teacher acts rather than scores student tokens.
- Pure token-scoring on-policy distillation gives +0.5 over SFT at 4B and +2.8 at 8B in the one head-to-head; DAgger-style gives +4.4 and +6.4 in the same table. The gap is consistent with the cold-start and unreliable-teacher findings.
- Corrections do not fix the context problem: overflow is the main residual failure after DAgger at 4B/8B.

### Gaps
- No comparison found between DAgger-style correction and trajectory compression/filtering (option C) on the same student.
- SWE-OPD has no rejection-sampled SFT baseline and no student below 9B; its appendix (trajectory-length effects) was not read.
- No paper found that reports how on-policy distillation changes a small SWE student's episode length or thinking length.

## 6. Teacher-side control without retraining (option B), and retraining the teacher (option A)

### Takeaway
No published work fine-tunes a teacher on a student's successful episodes; the closest (RL-adapting the teacher to continue student prefixes) is math-only, gains 3-4 points, costs a teacher training run, and lowered one teacher's own accuracy by 6.6 points. Giving a frozen teacher better context (a first-thought prefix, a hint, execution evidence, the student's history) is proven in several papers, and one head-to-head shows a context-conditioned off-the-shelf teacher matching an RL-trained teacher at under a quarter of the compute. No paper tests a teacher prompted with a step budget or a restricted tool set.

### Cited Findings

Retraining or adapting the teacher
- SPTA: teacher trained with GRPO to continue truncated student rollouts (cut at 1-90%), then ordinary on-policy distillation: student avg accuracy 31.52 -> 35.30 (Qwen3-4B pairing) and 30.20 -> 33.23 (7B -> 1.5B) and 41.97 -> 42.79 (1.5B pairing). Teacher RL from clean prompts gives only 31.97 / 32.36. Adaptation cut the Qwen3-4B teacher's clean accuracy by 6.60 points. Math only; single seed; not compute-matched against longer distillation; no prompting or filtering baseline. — [SPTA](https://arxiv.org/abs/2611.03133)
- Student-Informed Teacher Training (robotics, ICLR 2025): the teacher's reward is penalised by the teacher-student action difference so it "learns behaviors the student can actually imitate"; it raises student return in maze, quadrotor and manipulation tasks. — [Messikommer et al.](https://arxiv.org/abs/2412.09149)
- CARD (NeurIPS 2026): an RL-trained rewriter turns "solver trajectories" into "teaching trajectories" using a reward for matching the student's predictive distribution and a reward against misleading failed steps; "outperforms distillation from raw teacher trajectories" (abstract only; no numbers read). — [CARD](https://neurips.cc/virtual/2026/poster/148685)
- Using a weaker teacher instead of adapting a strong one: small-teacher CoT beats large-teacher CoT for 0.5B-1.5B students, and a 1:4 mix is best for 3B. — [Li et al. 2025](https://arxiv.org/abs/2502.12143)

Conditioning or prompting a frozen teacher
- First-thought prefix: +0.75 to +2.41 average points, 0.5B-7B students. — [Kang et al. 2025](https://arxiv.org/abs/2505.17612)
- One hint at the start of the student's own rollout: +8.2 vs +1.0 for plain self-training (72B); "HHD ensures the data distribution aligns perfectly with the model's policy"; dense expert judging creates "a severe off-policy distribution shift". — [Hindsight Hint Distillation](https://arxiv.org/abs/2605.11556)
- GC-OPD: an off-the-shelf Qwen3-32B teacher scoring student tokens with retrieved execution evidence lifts a Qwen3-4B student on ScienceWorld from 24.70% (plain on-policy distillation) to 48.78%, above the 46.66% obtained with a GRPO-trained teacher; 281 GPU-hours vs 1,217 including the teacher's RL (1,169 of those; compute measured for the 1.7B student). The untrained teacher itself scores 29.74% vs 48.43% after GRPO. — [GC-OPD](https://arxiv.org/abs/2609.37522)
- Privileged guidance given only to a frozen teacher that shares the student's checkpoint lifts Qwen3-8B from 17.2 to 81.7 (ToolQA) and 7.0 to 74.8 (OfficeBench); the trained students also take fewer actions (ToolQA 11.3 -> 6.3-7.5). — [Gao et al. 2026](https://arxiv.org/abs/2610.31918)
- OEC rewrites the student's history into the expert's system prompt and tool-call format before the expert continues; the expert is not told another model wrote the earlier steps. — [OEC](https://arxiv.org/abs/2512.14895)
- D-Skill (no weight update): a teacher-grade analyst compares teacher and student traces and writes a "student-targeted skill"; closes 75-95% of the teacher-student gap for 35B-class and API students; one pass beats SFT on teacher trajectories (75.5 vs 49.5-55.5 on SpreadsheetBench) but it "cannot supply fundamental capabilities the student lacks". — [D-Skill](https://arxiv.org/abs/2610.28914)
- Same scaffold for teacher and student is the universal default: SWE-smith (SWE-agent, 75-step cap for both), R2E-Gym (40-step cap, 4 tools), mini-coder (bash-only mini-swe-agent for both), SERA (teacher capped at 115 steps). — [SWE-smith](https://arxiv.org/abs/2504.21798); [R2E-Gym](https://arxiv.org/abs/2504.07164); [mini-coder](https://rdolmedo.github.io/blogs/minicoder.html); [SERA](https://arxiv.org/abs/2601.20789)
- Teacher-side tool hygiene: SWE-Lego prunes tools and repairs malformed teacher tool calls, moving the teacher's valid rate 27-29% -> 30% and average turns 65.5-66.6 -> 62.5. — [SWE-Lego](https://arxiv.org/abs/2601.01426)
- A study of prompt-level control of coding-agent behaviour did not test steering a teacher by prompt, step budget or tool subset. — [Agent trajectories as programs](https://arxiv.org/abs/2606.16988)

### Inferences
- Option A as stated (SFT the teacher on the student's successes so it writes in the student's style) has no published test. Its nearest relatives show a real but modest effect in math and a cost: a full teacher training run plus a measured loss of teacher accuracy. For a teacher that cannot be fine-tuned cheaply, the GC-OPD comparison is the strongest evidence that conditioning a frozen teacher is the better buy.
- Evidence ranking for closing the style mismatch, by strength of published support on agent tasks: E (teacher acts from student states, masked loss, verified and de-looped) > C (compress steps, drop loops and always-solved tasks, mask error steps) > B (hint/prefix/evidence conditioning; proven, but not for "work within N steps / these tools" prompts) > D alone > A (untested on agents).
- B, C and E share one teacher generation pass and can be combined in it: the teacher continues the student's episode in the student's format (E), under a short hint (B), and the result is filtered and step-masked (C).

### Gaps
- No evidence found for or against prompting a teacher to respect a student's step budget, context budget or tool subset during data generation, with the student's result measured.
- No evidence found for fine-tuning a teacher on student episodes for any agent task.
- SPTA has no agent experiment and no test of whether an adapted teacher transfers across students.
- CARD's numbers and model sizes were not available from the poster page.

## 7. Practical cost: trajectories and training time to move a small model by a few points

### Takeaway
A few hundred verified teacher trajectories buy about 9-16 points from a near-zero base at 4-8B; a few thousand on-policy episodes with teacher supervision buy another 3-6; most data-cleaning steps buy 1-4 each. Reported training runs for 4-8B students fit on 2-4 80GB GPUs in under a day; wall-clock time and dollars are rarely reported.

### Cited Findings
- 491 trajectories -> +8.8 (7B), +12.4 (14B), +13.6 (32B) on Verified; up to 5 epochs, 32K context, 2-8 H100. Environment construction cost ~200 annotation hours and 10,000 CPU core hours. — [SWE-Gym](https://arxiv.org/abs/2412.21139)
- 684 teacher trajectories -> Qwen3-4B 11.2 -> 22.9 (3 epochs); then 5 x 512 on-policy tasks with teacher labels -> 27.3; all on 4 A100. — [Revisiting DAgger](https://arxiv.org/abs/2605.12913)
- 2k trajectories -> 7B 15.2%; 500 -> 32B 28.2%; 5,016 -> 32B 40.2%. Task pipeline cost $1,360 ($1,000 bug generation, $160 installs, $200 issue text). — [SWE-smith](https://arxiv.org/abs/2504.21798)
- About $0.52 per SWE-smith trajectory with Claude 3.7 Sonnet; SERA-32B end to end "40 GPU days ($2,000)"; repository specialisation ~8,000 trajectories for ~$1,300, at which the 32B student matches its teacher on Django (52.23 vs 51.20). — [SERA](https://arxiv.org/abs/2601.20789)
- 3,321 trajectories, 2 epochs, 20K context -> 7B 19.0, 14B 26.8, 32B 34.4. — [R2E-Gym](https://arxiv.org/abs/2504.07164)
- ~1,000 OEC episodes added to 2,000 teacher trajectories -> +4 points over 3,000 teacher trajectories (32B). — [OEC](https://arxiv.org/abs/2512.14895)
- 2,784 trajectories, 2 epochs, 65,536-token sequences, 2 x A100 80GB, ~17 hours -> +6.2 (raw) to +10.2 (refined) on a Qwen3.5-4B already at 44.8% (self-reported). — [model card](https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft)
- 400k trajectories (~5.5B tokens) -> 4B 26.8, 1.7B 18.6; models "can be post-trained on a single 80GB GPU-or smaller". — [mini-coder](https://rdolmedo.github.io/blogs/minicoder.html)
- ~18k trajectories, 4 epochs, 128K context -> 8B 42.2. — [SWE-Lego](https://arxiv.org/abs/2601.01426)
- 300k + 13.2k trajectories, up to 3 epochs, 128K context -> 7B 52.7; for the 14B, scaling 4k -> 150k source PRs moves 42.1 -> 49.1. — [SWE-Zero to SWE-Hero](https://arxiv.org/abs/2604.01496)
- On-policy distillation for a 9B SWE student: 4-5K rollouts (one per task), one epoch, 1,024 GPU-hours online or 416 offline (176 rollout + 48 teacher scoring + 192 training; internal ~4K-task set) -> +2.3 to +5.8 on Verified across variants. — [SWE-OPD](https://arxiv.org/abs/2611.21020)
- RL on top of SFT: +5.8 at 4B (SWE-Master), +1.2 at 8B with 64 H800 GPUs (Klear), +1.1 at 4B (SWE-TRACE). — [SWE-Master](https://arxiv.org/abs/2602.03411); [Klear-AgentForge](https://arxiv.org/abs/2511.05951); [SWE-TRACE](https://arxiv.org/abs/2604.14820)
- Single data-design steps: step-level error masking +2.0 (8B); turn-ordered curriculum +0.4 (8B); semi-resolved trajectories +1.2; difficulty filter +3.6 (32B); trajectory compression +4.2 (4B); repetition filter +6 (7B, Lite). — [SWE-Lego](https://arxiv.org/abs/2601.01426); [SWE-Master](https://arxiv.org/abs/2602.03411); [SWE-TRACE](https://arxiv.org/abs/2604.14820); [OEC](https://arxiv.org/abs/2512.14895)
- Verification of trajectories by tests is not required for SFT data quality (no significant difference across verification thresholds, p = .066). — [SERA](https://arxiv.org/abs/2601.20789)
- Teacher-token cost of a targeted correction: 811-1,260 tokens per intervention. — [Student-Centered Distillation](https://arxiv.org/abs/2509.14257)

### Inferences
- "A few points" at 4-8B costs on the order of 1,000-3,000 extra episodes when they are on-policy with teacher supervision, or one data-cleaning pass over existing teacher data; it does not require a teacher training run.
- Option A adds a teacher fine-tune (the only measured analogue, GRPO on a 32B teacher, took 1,169 GPU-hours) on top of the same student-side cost as E.

### Gaps
- Wall-clock training time and dollar cost are missing from almost every SWE paper read (SWE-Gym, SWE-smith, R2E-Gym, SWE-Lego, Klear, SWE-Master, SWE-TRACE, Devstral, mini-coder).
- No cost figures found for adapting a teacher on an agent task.
