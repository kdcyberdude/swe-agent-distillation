# OPD + group-reward speed-ups: literature check (2026-12-01)

Setting: Gemma E4B LoRA r32, per-token A = (log q_T − log p_S) + 0.5·(R − mean_task R), 4 rollouts × 2 tasks, lr 1e-5, ≤10-update staleness. 56% of groups all-fail.

## Ranked changes (value per hour, 40 h deadline)

**1. Aggregate the loss at token level and use truncated importance weights instead of hard clipping.** Cost: about 1 h.
- Token level means summing over all tokens in the batch and dividing by a constant, not dividing by each sequence's length. Truncated weights means a stop-gradient ratio capped at about 2–5, as in CISPO.
- Dr. GRPO (2503.20783, Qwen2.5-Math-7B): dividing by each sequence's length gives tokens of long wrong answers less weight per token, so the policy drifts toward long failures. Removing that division kept accuracy and saved tokens.
- DAPO (2503.14476, Qwen2.5-32B) and Lite PPO (2508.08221, Qwen3-4B/8B base) both found token-level aggregation better for base models. For aligned models the gain was small.
- M2PO (2510.01161, 1.7B–32B): data stale by 256 or more updates still matched on-policy training, but only when the second moment of the ratio was constrained. Plain ε-clipping mostly silences high-entropy tokens.
- ScaleRL (2510.13786): these choices change how efficiently compute turns into accuracy, not the final ceiling. Expect faster and steadier learning, not a higher peak.
- Before changing anything, log the fraction of tokens that get clipped.
- Evidence: strong for math RL, untested on agents.

**2. Rebalance the reward term.** Cost: under 1 h.
- Lite PPO (Qwen3-4B) found group mean plus batch-level std (not per-group std) the most robust normalisation. Our raw 0.5·ΔR is often about 0.06 in failed groups, while per-token OPD terms are about 1 nat, so the reward signal is swamped.
- Normalise the reward advantage by batch std, or raise its weight, for groups that contain a solve.
- Following DAPO dynamic sampling, groups where every rollout gets the same reward should contribute only the OPD term.
- Do not amplify the count/order shaping. No paper validates matching the teacher's tool-call count or order, and our own measurement (45–54%) says it does not predict solving. The nearest evidence, 2605.07276 (agentic compile-fix), helped with *layered outcome* rewards and step-level process scores, not with structure matching.
- Evidence: medium.

**3. Raise the LR to 2e-5 (A/B against 1e-5).** Cost: a config change.
- LoRA Without Regret (thinkingmachines.ai/blog/lora; Llama-3.1-8B, Qwen3-8B; SL and RL): the best LoRA LR is about 10× the full fine-tuning LR. The authors' anecdotal figure for runs under 100 steps is about 15×.
- Full-FT RL LRs for 4–8B models are about 1e-6 (DAPO, Lite PPO), so 1e-5 is inside the band, not far too low.
- This assumes their parametrisation (alpha = 32, scale alpha/r). If our alpha/r is not 1, the effective LR moves with it, so check that first.
- Evidence: medium. The gain is modest.

**4. Make OPD focus on informative tokens using only data we already have.** Cost: 2–3 h.
- TIP (2604.14084; Qwen3, Llama, Qwen2.5 pairs; math and DeepPlanning): two groups of tokens carry the signal. One is the top half by *student* entropy. The other is low-entropy tokens with a large gap |log p − log q|, where the student is confidently wrong. Training on 50% of tokens matched or beat all tokens. Training on fewer than 20% beat full OPD on DeepPlanning. Accuracy figures were not checked.
- Both signals come from student logits and the sampled-token teacher score, so the different tokenizer is not a problem.
- KDRL (2506.02208; 1.5B student, 7B teacher): combined KD + GRPO scored 57.2 against 54.6 for GRPO and 56.1 for pure reverse-KL OPD. Annealing the KD weight from 5e-3 to 1e-3 was best. Dropping KD on solved responses kept accuracy and shortened outputs. Top-k KL was unstable.
- Cheapest test: mask the OPD term on solved episodes and anneal its weight.
- Our plateau after about 40 updates matches 2608.31046 (Qwen3-1.7B). There, OPD gains came mostly from suppressing the student's own low-probability tokens, and a fixed negative advantage matched teacher scores. So keep OPD as a regulariser and look to the reward for solve gains.
- Evidence: weak to medium, from small models on math.

**5. Use teacher-prefix rollouts on all-fail tasks (BREAD-style).** Cost: 4–8 h, because the harness has to replay the teacher's first k tool calls and their observations.
- BREAD (2506.17211; Qwen2.5-1.5B/3B-Instruct): when 0 of 8 rollouts succeed, binary-search the prefix of an expert trace until the success rate is usable, and train only on the student's continuation.
  - Qwen2.5-1.5B on MATH: 0.59 → 0.79 vs GRPO.
  - About 3× fewer steps to reach the best baseline.
  - SFT on expert traces *hurt* the small models.
- QuestA (2507.13266, 1.5B math): partial-solution hints.
- LUFFY (2504.14945, mainly Qwen2.5-Math-7B): mixes in off-policy traces. It trains weak models where on-policy RL fails.
- Agent-RLVR (2506.11425; SWE, Qwen2.5 14B–72B, offline DPO): guidance only on failed attempts; 6.8 → 18.0% for 14B.
- This is the only option that gives a solve-vs-fail signal on the 56% of tasks that are dead today. It is also the riskiest within 40 h.
- Evidence: strong for small models on math, medium for SWE.

## Do not do now
- **GSPO** (2507.18071, Qwen3-30B-A3B MoE, single-turn). Its sequence-level ratio is a geometric mean over thousands of tokens across about 25 turns. With per-token OPD advantages we would need the GSPO-token variant. Agent papers disagree: SORL 2511.20718 and ATPO 2601.04767 favour turn-level ratios, while SAMPO 2602.21534 favours sequence-level. If ratios explode, use truncated IS (change 1) instead.
- **Forking-token-only masking** (2506.01939). It gave +11 on AIME'25 at 32B but only parity at 8B. At 4B, expect nothing.
- **Forward or top-k KL** (EOPD 2603.07079: +1.4 to +5 pass@8 on 0.6–4B). It needs full teacher distributions over a shared vocabulary, which our cross-tokenizer setup does not have.
- **RLOO or REINFORCE++ instead of group-mean.** The baselines differ only by a scale factor of n/(n−1) for 4 rollouts, so there is no measurable difference.

## Sources
arXiv: 2503.20783, 2503.14476, 2507.18071, 2508.08221, 2510.01161, 2510.13786, 2506.01939, 2604.14084, 2603.07079, 2608.31046, 2506.02208, 2506.17211, 2507.13266, 2504.14945, 2506.11425, 2605.07276, 2511.20718, 2601.04767, 2602.21534; thinkingmachines.ai/blog/lora, thinkingmachines.ai/blog/on-policy-distillation.
