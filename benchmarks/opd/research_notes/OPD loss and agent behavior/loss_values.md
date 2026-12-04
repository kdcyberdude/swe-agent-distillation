# Published OPD loss values and convergence behavior

Scope: per-token reverse KL / teacher-minus-student log-prob gap reported in on-policy distillation (OPD) work, what counts as "converged", step/token budgets before downstream gains, theoretical floors, and whether the loss is a proxy for task metrics. Research done 2026-11-26. About 15 tool calls; several PDFs were read via local text extraction.

Headline: no source found in this pass prints an absolute per-token reverse-KL number, either a start or plateau value, for a non-trivial teacher-student pair. Papers plot overlap ratio, entropy, gradient norm and benchmark score far more often than the KL value itself. The 0.40 -> 0.17 trajectory therefore cannot be benchmarked against a published "converged" number. Published work instead judges convergence by benchmark plateau and by the overlap/entropy signatures described below.

## Q1. What per-token reverse KL values do published OPD works report (start, end, plateau)?

### Takeaway
The Thinking Machines blog says reverse KL falls to "near-zero" only in a self-distillation setting, where the teacher is the student's own earlier checkpoint. It gives no numeric KL for the cross-model math run. The 2026 follow-ups I read also report no absolute KL values. Their convergence signals are top-k overlap (72% -> 91%), entropy gap, and benchmark plateau.

### Cited Findings
- TM blog: "When the student behaves identically to the teacher, reverse KL is zero." The blog uses discount factor 0, i.e. per-token reverse KL with no future-KL term. — [Thinking Machines, On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- TM blog, self-distillation / personalization recovery (described from a figure): "The reverse KL decreases to near-zero and the AIME score is recovered in under 10 gradient steps." No axis values are stated in the text. The teacher is the same model family and an earlier checkpoint, so a floor near 0 is expected there. — [TM blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- TM blog, main math run (Qwen3-8B-Base student after SFT; Qwen3-32B named as teacher, with the text also noting Qwen3-8B was used because it performed slightly better): the text has no numeric per-token KL. The fetched page summary also gives no plot axis values. — [TM blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Tinker cookbook distillation recipes report final AIME'24 numbers but no `teacher_kl` reference values. — [tinker-cookbook distillation recipes](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation)
- Li et al. 2026, "Rethinking OPD" (ICML 2026). Successful OPD: top-k overlap ratio between student and teacher rises "from 72% to 91%", the entropy gap narrows, and shared top-k tokens hold 97-99% of the combined probability mass. Failing runs "show stagnant overlap and persistent entropy mismatch from the outset." These numbers are stated in the text; the paper reports overlap, not KL magnitude. — [arXiv 2604.13016](https://arxiv.org/pdf/2604.13016)
- Li et al. 2026, Figure 12 (read from the plot axes): over about 260 steps, the overlap ratio axis spans about 0.66-0.90, student entropy about 0.6-3.0, and gradient norm 0-12.5. With 10K and 15K max response lengths, runs show "late-stage collapse, with the overlap ratio dropping sharply, accompanied by spikes in student entropy and gradient norm." — [arXiv 2604.13016](https://arxiv.org/pdf/2604.13016)
- Li et al. 2026 define the sampled-token reward as the sequence-mean teacher-minus-student log-prob, r̄(y) = (1/T) Σ_t [log π_T − log π_θ]. This is the same quantity as our loss without the importance weight, so it is the closest published analogue. They report its discriminative power (correct vs incorrect AUROC 0.73 and 0.75), not its magnitude. — [arXiv 2604.13016](https://arxiv.org/pdf/2604.13016)
- Shao et al. 2026 (Fudan): token-level analysis of the K2 reverse-KL estimator. Training dynamics figures plot rollout score, actor entropy and gradient norm, but no KL value. Mean rollout score for Qwen3-1.7B-Base runs to step 222 is about 0.18-0.26 on the plot axis (read from the figure). — [arXiv 2608.25643](https://arxiv.org/pdf/2608.25643)
- Entropy-Aware OPD (2026): reverse KL is defined but never quantified during training. Only forward KL on high-entropy tokens is plotted, and only qualitatively. — [arXiv 2603.07079](https://arxiv.org/html/2603.07079v1)

### Inferences
- The importance-weighted sampled-token gap is a single-sample (Monte Carlo) estimate of per-token reverse KL. In expectation it is ≥0, but per-batch values are noisy. A 0.40 -> 0.17 nats/token fall is a 57% reduction. No published reference point exists to call 0.17 "high" or "low" for a cross-family, cross-tokenizer, 4B-vs-much-larger agentic pair.
- In public work, "converged" in practice means the benchmark score plateaus (TM: ~150-200 steps) and overlap/entropy alignment saturates (Yang et al. 2026, below). A specific KL threshold is not the criterion.

### Gaps
- MiniLLM (Gu et al.), GKD (Agarwal et al.), DistiLLM / DistiLLM-2 and the Qwen3 technical report were not opened in full this session. The GKD arXiv abstract page has no training-curve numbers. To my recollection, these papers report final task metrics (ROUGE, GSM8K, Rouge-L on instruction following) rather than per-token KL curves. This is not re-verified and should not be quoted.
- TM blog plot axis values for the KL curves were not available in the fetched text.

## Q2. Batch sizes, steps, tokens, learning rates, LoRA vs full FT, and when benchmark gains appear

### Takeaway
Published OPD runs reach most of their gain in about 100-200 optimizer steps. Batches are large: 64-512 prompts x 4 samples, i.e. hundreds to thousands of sequences per step. Learning rates are about 1e-6 for full fine-tuning in verl-style setups and 1e-4 for Tinker LoRA rank 128. Our run is 37 updates of 8 episodes each. That is far fewer, but much longer, sequences per step than the published runs, at a lower LoRA lr (2e-5).

### Cited Findings
- TM blog main run: 64 prompts x 4 samples per batch. It reaches ~70% AIME'24 at ~150 steps (~77K prompts), starting from an SFT checkpoint at ~60% (400K prompts). SFT alone was extrapolated to need ~2M prompts for 70%. — [TM blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- TM blog self-distillation: score recovered in <10 gradient steps, vs 70 steps for RL. The blog claims 7-10x fewer gradient steps and ~50-100x compute efficiency. It also reports a single-prompt experiment: 20 steps x 256 rollouts. — [TM blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- TM blog compute table: on-policy distillation uses 8.4e19 teacher FLOPs and 8.2e19 student FLOPs, for 9-30x compute efficiency vs extrapolated SFT-2M. Qwen3 numbers quoted by TM: RL took 17,920 GPU-hours and OPD 1,800 GPU-hours. AIME'24 scores were 67.6 (RL) vs 74.4 (OPD), and GPQA-D 61.3 vs 63.3. — [TM blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- TM blog LoRA: rank 128 for self-distillation. In a rank-32 comparison, LoRA trails full fine-tuning by 13% after SFT but only by 6% after OPD (figure caption). — [TM blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Tinker cookbook (current, Qwen3.5-9B-Base student / Qwen3.5-9B teacher):
  - Reasoning OPD: lr 1e-4 with LoRA rank 128 (5e-5 for full FT), groups_per_batch 512, ~200 steps, 16K-token rollouts. Reaches AIME'24 ~76.7% vs ~65% after 3000 SFT steps.
  - Personalization OPD: lr 1e-4, rank 128, 64 groups per batch; IF-eval recovers within ~100 steps.
  - Multi-turn agentic (Harbor) OPD recipe: lr 1e-4, LoRA rank 8, group_size 4, groups_per_batch 8 (32 trajectories/step), max_turns 10, 24,576 tokens per trajectory, kl_penalty_coef 1.0. No results reported.
  — [tinker-cookbook distillation](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation)
- Shao et al. 2026: Qwen3-8B teacher -> Qwen3-1.7B-Base / 4B-Base students on 57K DeepMath. AdamW, lr 1e-6, 10 warmup steps, global batch 512, 2 epochs, 32 H20 GPUs; checkpoints evaluated at step 222. Their Fig. 1 caption marks "step 55 · 1.18M tokens" for Qwen3-1.7B. — [arXiv 2608.25643](https://arxiv.org/pdf/2608.25643)
- Entropy-Aware OPD: B=128 prompts, mini-batch 32 (4 gradient steps per iteration), lr 3e-6 cosine, 2-3 epochs, 4096-token max responses. Students were Qwen3-0.6B/1.7B/4B-Base and the teacher Qwen3-8B (non-thinking). — [arXiv 2603.07079](https://arxiv.org/html/2603.07079v1)
- Li et al. 2026 ran their length study for 200 steps, with lr 1e-6 in the GRPO teacher training. — [arXiv 2604.13016](https://arxiv.org/pdf/2604.13016)

### Inferences
- Published gains show up within tens to ~200 steps, but each of those steps carries 256-2048 sequences. In sequences seen, our 37 x 8 = 296 episodes is roughly one TM step (256 sequences). In tokens (37-150M) it is larger, because agentic episodes are long. Gradient-noise-wise, 8 episodes per update is a much smaller batch than any published recipe.
- Our lr (2e-5, LoRA r32) is 5x below Tinker's LoRA default (1e-4, rank 128). Tinker's only agentic recipe uses rank 8 at 1e-4.

### Gaps
- No published OPD run on SWE-style multi-turn agentic coding with reported loss values or benchmark-vs-step curves was found. The Tinker Harbor recipe has no published results.
- Exact TM AIME-vs-step intermediate points are only in the figure.

## Q3. Is there a theoretical or practical floor where reverse KL cannot reach zero?

### Takeaway
Yes. Reverse KL reaches ~0 only when the student can represent the teacher, as in self-distillation. Capacity gap, thinking-pattern mismatch, and long-horizon prefix drift all leave a residual. The literature describes these qualitatively and does not quantify the floor. Tokenizer mismatch would add a further residual from span alignment; I found no published number for it.

### Cited Findings
- KL reaches "near-zero" in self-distillation (same-model teacher). — [TM blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- A capacity gap between teacher and student "can diminish or even reverse the benefits of distillation". OPD shows the same phenomenon: "a stronger teacher may fail to improve the student". — [Yang et al. 2026, Distilling the Shape of Uncertainty](https://arxiv.org/pdf/2610.39020)
- OPD success requires compatible thinking patterns, and the teacher must offer "genuinely new capabilities beyond what the student has seen". Same-family 1.5B and 7B teachers appear "distributionally indistinguishable" from the student's view. — [Li et al. 2026](https://arxiv.org/abs/2604.13016)
- Teacher signal quality degrades with depth. The teacher's accuracy advantage when continuing from student prefixes falls "from +0.37 at a 1K prefix to just +0.02 at a 16K prefix". The authors say OPD "may not extend cleanly to longer-horizon settings such as extended chain-of-thought or agentic multi-turn interaction." — [Li et al. 2026](https://arxiv.org/pdf/2604.13016)
- Reward/teacher confidence declines over long generations, weakening the reverse-KL corrective signal and letting drift compound. — [Lookahead Group Reward, arXiv 2605.30833](https://arxiv.org/html/2605.30833) (search-result summary only; not read in full)
- Top-k subset KL used in some implementations "discards mass outside S_t and therefore remains an approximation to the full-vocabulary reverse KL". — [Li et al. 2026](https://arxiv.org/pdf/2604.13016)

### Inferences
- For a 4B student and a much larger, different-family teacher with cross-tokenizer span alignment on long agentic traces, all three residual sources apply: capacity, pattern mismatch, and long-prefix drift. A plateau well above 0 should be expected. A falling loss that stalls at some nonzero level is not by itself evidence of a bug.
- Span-aligned cross-tokenizer log-probs sum over different segmentations. Segmentation ambiguity alone can leave a nonzero gap even when the two models agree on the text. This follows from the definition, not from a published measurement.

### Gaps
- No paper found quantifies a reverse-KL floor (in nats/token) as a function of the capacity gap or tokenizer mismatch.
- HF's cross-tokenizer OPD write-up (GOLD/ULD, "Unlocking On-Policy Distillation for Any Model Family") did not render via fetch, so its numbers were not collected. — [HF Space](https://huggingface.co/spaces/HuggingFaceH4/on-policy-distillation)

## Q4. Is per-token reverse KL a good proxy for task performance? Reports of loss falling while metrics fall?

### Takeaway
Only partly. TM argues low reverse KL always means teacher-preferred behavior, so the objective is "unhackable". The 2026 analyses show that training dynamics can be decoupled from benchmarks. In those analyses, distilling toward a weaker or mismatched teacher drives the student's score down while the student matches the teacher better, and late-stage collapse in long-response runs comes with degrading metrics. KL relative to the teacher measures imitation, not task success. It tracks task success only when the teacher is better on the student's own states.

### Cited Findings
- TM: "low KL always corresponds to a high probability of desirable behavior from the teacher model's point of view"; reverse KL is described as "unhackable". — [TM blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Reverse distillation: distilling R1-Distill-1.5B into JustRL-1.5B makes the student "regress to its pre-RL performance". R1-Distill-7B, despite higher benchmark scores, "drives the student to the same regressed level". This shows OPD minimizing reverse KL toward a teacher can lower task scores, and that "training dynamics can be entirely decoupled from benchmark scores". — [Li et al. 2026](https://arxiv.org/pdf/2604.13016)
- Long max-response runs (10K-15K tokens): performance "plateaus or declines", with late-stage collapse (overlap drop, entropy and gradient-norm spikes) originating at late tokens and propagating backward. — [Li et al. 2026](https://arxiv.org/pdf/2604.13016)
- Failing teacher (R1-Distill-7B) gives large per-token advantages but persistently small gradient norm. The authors hypothesize anisotropic per-token signals that cancel, so "a globally informative reward does not guarantee a locally exploitable one". — [Li et al. 2026](https://arxiv.org/pdf/2604.13016)
- The sequence-mean teacher-minus-student log-prob separates correct from incorrect rollouts with only AUROC 0.73-0.75. — [Li et al. 2026](https://arxiv.org/pdf/2604.13016)
- Entropy Shape Correlation (ESC) "closely tracks the student's downstream performance: average performance rises alongside ESC and levels off once ESC saturates". By contrast, the entropy gap ΔH "does not distinguish successful from failing runs, as all runs converge to similarly low values". — [Yang et al. 2026](https://arxiv.org/pdf/2610.39020)
- Greater argmax agreement "does not consistently improve accuracy across model pairs". Repeatedly flipping KL- or mass-selected tokens to the teacher's choice raises accuracy from 28.4% to 74.5% (teacher 76.9%), and KL-based selection beats random flips by 15-18 points. — [Demystifying OPD, arXiv 2610.19145](https://arxiv.org/abs/2610.19145) (abstract only)
- Reverse-KL OPD's mode-seeking cuts diversity: the student keeps 6.8% high-entropy tokens vs the teacher's 18.5% (AIME). This can hurt pass@k. — [Entropy-Aware OPD](https://arxiv.org/html/2603.07079v1); OPD's lower entropy comes mainly from token-level reverse KL — [arXiv 2610.03529](https://arxiv.org/pdf/2610.03529) (search summary only)
- An offline alternative: OPD is useful mainly for aligned, high-overlap pairs; for misaligned pairs Semi-OPD (offline student rollouts) is reported better. — [arXiv 2610.11291](https://arxiv.org/pdf/2610.11291) (search summary only)

### Inferences
- For our run, a loss fall from 0.40 to 0.17 shows the student is imitating the teacher more closely on its own states. It does not show SWE pass-rate gains. Gains should be confirmed by held-out task resolve rate, and convergence monitored with overlap@k / entropy alignment where possible.
- The risks the literature flags apply directly to our setting: long agentic trajectories, a different-family teacher, and a large capacity gap. Specifically:
  - late-token instability (watch per-position loss and entropy over turn depth);
  - mode collapse / entropy drop;
  - a teacher whose advantage shrinks deep into the trajectory.

### Gaps
- No agentic or SWE OPD study reporting the KL-vs-resolve-rate relation was found.
- No paper reports a case where a *correct, stronger* teacher's KL kept falling while task metrics fell, apart from the long-response collapse and mismatched-teacher regressions above.
