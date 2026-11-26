# Our OPD against the SWE-OPD reference implementation

Reference: `ernie-research/SWE-OPD` at commit 3794de8 (2026-11-24), cloned to
`/alex/gemma_swe_artifacts/refs/SWE-OPD` (outside this repository). This is the code behind the paper
*SWE-OPD: On-Policy Distillation for Agentic Coding* (arXiv 2611.21020). The OPD-specific code is in
`offline_opd/slime/slime/backends/megatron_utils/loss.py`, `offline_opd/slime/examples/coding_agent_opd/`
and `vanilla_opd/slime/examples/coding_agent_opd/`. File references below are relative to that clone.

## Axis by axis

| Axis | SWE-OPD | Ours | Verdict |
|---|---|---|---|
| Sampled-token (ST) estimator | PPO-clipped policy gradient on the sampled token, A = stopgrad(log q − log p_current), ratio against the rollout policy, ε = 0.2 both sides, no advantage normalisation (`loss.py:3787-3834`, `ppo_utils.py:132-136`) | Same advantage and ratio; until r6 truncated importance weights (the gradient kept flowing outside the band); `--ppo-clip 1` from r7 | Aligned from r7 |
| Their online ST | `token_reverse_kl` = `log p − log q` with no detach and no ratio: the teacher changes the loss value but not the gradient (their own `OFFLINE_OPD_FORMULAS.md` §8) | Teacher enters through the advantage | Their online ST path is not the reverse-KL gradient; ours is. Their headline online runs used top-K RKL |
| Top-K reverse KL (K = 128) | Their main online loss; needs a shared vocabulary | Not possible across tokenizers | They also use ST for the cross-tokenizer run |
| Cross-tokenizer alignment | Each side rendered by its own template and checked fail-closed; byte-offset chunks that are token boundaries on both sides; format markers paired as structure; n:m chunks get `sum(teacher)/n` per student row; unalignable rows go to a "student anchor"; abort below 90% aligned (`glm_ds_align.py`, `xvocab_chunk.py`, `teacher_trajectory.py:1355-1404`) | Same design (text units and structural atoms, spans whose ends are token boundaries on both sides, teacher rendering must equal its chat template); span log-probabilities summed and the span ratio used, which is the exact gradient of the span likelihood; unalignable turns excluded; 97% of calls aligned (179/185) | Aligned. Their per-row `sum/n` split is an approximation; ours is exact |
| Student anchor | Unalignable rows pulled toward the rollout student's own log-prob (coef 1.0). On fresh data this is about zero; it only acts on stale groups | No loss on excluded turns | Minor. Matters only with policy lag |
| Normalisation | Token mean per trajectory, then mean over trajectories (`cp_utils.py:120-128`) | Same with `--episode-weighting 1` (from r2). r1's token mean let long looping episodes dominate | Aligned |
| Samples per optimizer step | 32 online (64 rollouts, 2 steps), 64 offline | 8 until r6; 16 from r7 | Ours is noisier per step |
| Optimizer | Full fine-tuning, Adam lr 1e-6 constant, betas (0.9, 0.98), weight decay 0.1, grad clip 1.0 | LoRA r32, AdamW lr 2e-5 → 1e-5 (r6) → 5e-6 (r7), betas (0.9, 0.999), no decay, clip 1.0 | LoRA usually needs about 10× full-FT lr; at half their batch, 5e-6 is roughly equivalent |
| Temperature | 1.0 for rollouts, top-p 0.95 at eval | 1.0 for rollouts, no filtering (checked per call) | Aligned |
| Context and turns | 128k context, no compaction, 40–100 turns | 32k context, compaction at 14k, 40-call budget growing slowly | Ours is far tighter. 2–3 of 32 tasks overflow before the first call |
| Truncation | Truncated trajectories trained; out of turns counts as completed | Same | Aligned |
| Success filtering, reward | None. The reward is only logged ("no RL, no filtering by task success") | Binary reward at 0.3 beside the teacher; failed episodes at 0.3× weight (r7) | Our departure, made after r4/r5/r6 collapsed |
| Repetition | No loop handling. Repetition appeared under top-K RKL ("support escape"), not under ST | Loops appeared under ST with our weak student (r1, r5); `--repeat-penalty` and `--stop-repeats` | Our addition |
| Off-policy monitoring | Importance-weight mean/std/ESS, sequence-level weight as a drift alarm, clip fraction | Behaviour log-prob gap mean/max, refusal above 0.1, ratio-clipped spans | Similar intent |
| Data | 5K ScaleSWE tasks, one epoch | 2,471 validated tasks, curriculum by stage, repeated draws | Different |
| Evaluation | SWE-bench Verified (500), Pro (731), Multilingual (300), mean of four runs | 10 benchmark tasks, one run | Ours cannot detect a few-point gain |

## What the comparison says about our failures

1. **The paper refines a competent student.** Qwen3.5-9B starts at 57.9% on Verified and gains 2–6 points.
   Most of the prefixes it visits are sensible, so a teacher's per-token judgement on them is useful. Our
   student solves about 4% of the benchmark and fails most training attempts. On a failing prefix the
   teacher says how to continue that prefix, not how to avoid it, so it teaches style without competence.
   That is why plain OPD worked for them and drifted for us, and why we need what they did not: a
   curriculum at the solvable frontier, less weight on failed attempts, a repeat penalty and a brake.
2. **Their own loss had a gradient bug in one path** (online `token_reverse_kl`). It does not affect us,
   but "loss falls while behaviour worsens" is a warning they raise too.
3. **Batch and step size.** They take 32–64 trajectories per step at a full-FT lr of 1e-6. We took 8 at
   LoRA 2e-5. Our steps were larger and noisier, which fits our runs drifting within 10–15 updates.

## Questions not yet answered

1. **How good is the teacher on our tasks in our harness?** Never measured. Their teacher (Qwen3.6-27B) is
   far above their student. If Inkling-2-Mini solves few of our stage 1–2 tasks, OPD has little to
   transfer, and a stronger teacher (for example `harness-hub/Qwen3.8-27B-pi-adapted`) would matter more
   than any loss detail.
2. **Is a warm start on teacher successes worth it for a weak student?** The paper finds SFT on
   *unfiltered* teacher rollouts hurts a strong student. Filtered successes for a weak student is a
   different question nobody here has tested.
3. **Is our eval able to show progress?** Ten tasks, one run: each task is 10 points and the base solves 0.
   A larger held-out set (unseen stage-1/2 tasks) would show learning long before the 10 hard tasks move.
4. **Does the 32k context with compaction lose what the model needs?** They use 128k without compaction.
5. **Should the student think?** Thinking is off for our student and the teacher runs at reasoning effort
   0. Their GLM student thinks (their anchor reasons include `<think>` positions).
