# Gemma GRPO recipes, graded SWE rewards, normalisation, speed-ups (web research, 2026-12-01)

## 1. Official / semi-official Gemma RL recipes (quoted)
**No Unsloth GRPO notebook exists for Gemma 4 E4B or Gemma 3n E4B** (checked the `unslothai/notebooks/nb` listing; E4B has only Text, Vision, Audio and DPO notebooks). No ai.google.dev GRPO page was found.

| Source | Model | LoRA | LR / sched / optim | Other |
|---|---|---|---|---|
| Unsloth `Gemma4_(E2B)_GRPO.ipynb` (Sudoku and 2048 notebooks are the same apart from max_steps 60) | gemma-4-E2B-it | `lora_rank = 32`, `lora_alpha = lora_rank*2` | `learning_rate = 5e-5`, `warmup_ratio = 0.1`, `"linear"`, `"adamw_8bit"`, `weight_decay = 0.001` | `num_generations = 2`, `gradient_accumulation_steps = 2`, `max_steps = 100`, `epsilon = 0.2`, `epsilon_high = 0.28`, `loss_type = 'bnpo'`, temp 1.0, no `beta` set |
| Google blog "Multi-Turn Agentic RL with Tunix and Gemma 4" | Gemma 4 E2B (thinking) | not stated | `--learning_rate 2e-6`, `--lr_end 2e-7`, 100 steps | `loss_algo="gspo-token"`, `advantage_estimator="rloo"`, group 8, 8 boards × 8 games/step; held-out win rate 9.4% → 95% |
| Tunix GRPO demo (Kaggle-linked) | gemma-3-1b-it | `RANK = 64`, `ALPHA = 64.0` | `LEARNING_RATE = 3e-6`, warmup 0.1·steps, cosine decay, AdamW b2 0.99, wd 0.1 | `BETA = 0.08`, `EPSILON = 0.2`, `NUM_GENERATIONS = 2`, `MAX_GRAD_NORM = 0.1`, temp 0.9 |
| Unsloth `Gemma3_(1B)-GRPO.ipynb` | gemma-3-1b-it | `r = 8`, `lora_alpha = 8` | `5e-6`, warmup 0.1, cosine, `adamw_torch_fused` | `num_generations = 4`, `max_grad_norm = 0.1`, 50 steps |
| HF LLM Course ch.12.6 | gemma-3-1b-it | r 32, alpha 32 | `5e-6`, warmup 0.1, cosine, `paged_adamw_8bit`, wd 0.1 | `num_generations=6`, `max_grad_norm=0.1`, 250 steps |
| Unsloth `Gemma3_(4B)-Vision-GRPO.ipynb` | Gemma 3 4B | r 16, alpha 16 | `5e-6`, warmup 0.1, cosine | `loss_type = 'dr_grpo'`, `importance_sampling_level = "sequence"`, gens 4 |
| Databricks sgc-rl-gemma4-2b | gemma-4-E2B-it | r 32, alpha 64 | `5e-5`, linear, adamw_8bit | gens 2 |

The same sources' **SFT/DPO** settings: `Gemma4_(E4B)-Text`: r 8, alpha 8, `learning_rate = 2e-4 # Reduce to 2e-5 for long training runs`, warmup_steps 5. `Gemma3N_(4B)-Conversational`: r 8, alpha 8, `2e-4`. `Gemma4_(E4B)-DPO`: r 16, alpha 16, `5e-5 # Reduce to 5e-6 for long training runs`, beta 0.1.

Summary: Gemma GRPO recipes use 3e-6 to 5e-6 when alpha equals r. They use 5e-5 when alpha = 2r, but only in short runs of 60 to 100 steps. The 2e-6 recipe is the only official agentic one. All of these are short toy runs, and none comes from SWE work. Not verified: TRL's default `beta` (I believe it is 0.0 in recent versions); no official TRL Gemma GRPO example was found.

## 2. Graded reward for failed SWE episodes
- **SWE-RL** (Meta, 2502.18449, Llama-3.3-70B): reward = `difflib.SequenceMatcher` similarity to the oracle patch, or −1 if the format is wrong. 41.0% on Verified. Ablation: continuous 34.8 vs discrete exact-match 29.0 repair score. This figure comes from the alphaxiv summary and was not seen in the PDF.
- **Practitioner's Guide to Multi-turn Agentic RL** (2510.01132, Qwen3-8B, GRPO, SWE-Gym): binary 0.042 vs **ratio of tests passed 0.22**, from a base of 0.04. The test set is only 25 instances.
- **CodeLift** (2610.17224, Qwen3-30B-A3B): each test is weighted by how many patch groups fail it. Verified pass@1: binary 34.63, harmonic pass-rate 34.45, CodeLift **38.30**. Groups with non-zero advantage: 47.9% → 75.1%. A raw fraction-of-tests reward "collapses very fast" because easy regression tests dominate it.
- **Binary-only systems:** DeepSWE (Qwen3-32B; 23% → 42.2% over 200 steps; batch 64×8), Kimi-Dev (72B, "0 or 1"), SkyRL-v0 (7B 11 → 14.6%, 8B 3.6 → 9.4%, 14B 18.0 → 21.6%; reward not verified). None of these compared against a graded reward.
- **Satori-SWE** (2505.23604, 32B): potential-based reward, i.e. the change in patch score across self-refinement rounds. 35.8% greedy. No binary ablation found.
- SWE-Gym, SWE-smith and R2E-Gym use SFT/rejection sampling, not graded RL rewards (see §4).

## 3. Std normalisation
- **Dr. GRPO** (2503.20783, Qwen2.5-1.5B): dividing by the std gives "higher weights" to groups that are nearly all correct or all wrong. It removes the std; the paper shows shorter wrong answers but no clean accuracy number in the text.
- **Lite PPO / Tricks or Traps** (2508.08221, Qwen3-4B/8B-Base): with concentrated rewards, dropping the std "prevents abnormal gradient amplification". With hard data the choice barely matters. Best: **group mean + batch std**. GRPO and DAPO collapsed on 4B while Lite PPO kept improving (figure only).
- **ScaleRL** (2510.13786, 8B): prompt-level, batch-level and no normalisation all "performed similarly". Batch-level was chosen as "marginally better".
- DeepSWE removes the std and uses leave-one-out baselines.
- Implication (inference, not measured): when graded rewards within a group differ only slightly, per-group std scales that noise up to unit advantage. Batch-level std avoids this.

## 4. Cheap speed-ups
- **Zero-variance filtering**: DAPO drops groups with accuracy 0 or 1 (50 on AIME with 50% of R1-Zero's steps; the verl reproduction gets 52 with filtering vs 50 without). ScaleRL reports a higher asymptote with it (no number).
- **Curriculum**: Kimi-Dev drops prompts with pass@16 = 0, then adds 500 prompts per 100 steps once the threshold is reached. ScaleRL permanently removes prompts with pass rate ≥ 0.9. DeepSWE credits R2E-Gym's difficulty spread; SWE-Smith and SWE-Gym had high solve-none rates.
- **Replaying own successes**: Kimi-Dev adds recent positive samples to the batch (no ablation number seen). SWE-Gym fine-tunes on its own successes (rejection sampling): 32B reaches 19.7% on Lite. SWE-smith: 5,016 resolved teacher trajectories → 40.2%.
- **Compact filtering** (DeepSWE): masks trajectories that hit max context, steps or timeout; "prevents or delays reward collapse".
- **Entropy**: a fixed entropy bonus is fragile (Skywork-OR1, 2509.03493). Adaptive target entropy or clip-higher (0.28) is preferred.
- **SFT before RL** (2510.01132, TextWorld): 60 demos + 400 RL episodes beat both pure RL and pure SFT.

Sources: github.com/unslothai/notebooks/tree/main/nb; developers.googleblog.com/multi-turn-agentic-reinforcement-learning-with-tunix-and-gemma-4-on-google-tpus/; tunix.readthedocs.io/en/latest/_collections/examples/grpo_gemma.html; huggingface.co/learn/llm-course/en/chapter12/6; docs.databricks.com/aws/en/machine-learning/ai-runtime/examples/tutorials/sgc-rl-gemma4-2b; unsloth.ai/docs/models/gemma-4/train; arxiv 2502.18449, 2510.01132, 2610.17224, 2509.23045, 2505.23604, 2503.20783, 2508.08221, 2510.13786, 2503.14476, 2412.21139, 2504.21798, 2505.22312; together.ai/blog/deepswe; sky.cs.berkeley.edu/project/skyrl/.
