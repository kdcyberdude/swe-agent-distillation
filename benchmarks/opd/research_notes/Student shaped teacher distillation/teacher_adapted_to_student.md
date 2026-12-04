# Adapting the teacher to the student in knowledge distillation (evidence up to Nov 2026)

Reading guide. Every finding carries a domain tag: **[Vision]** = image-classification KD, **[NLP-cls]** = BERT-style classification KD, **[LLM]** = generative language models, **[Agent]** = tool-using LLM agents, **[IL]** = imitation learning / robotics. "Points" means absolute percentage points unless stated. Numbers were read from the papers' arXiv/ACL/NeurIPS pages on 2026-11-29; two papers (SmartAD, Kang et al.) were read directly from the PDF, the rest through an automated page reader, so table values that exist only in figures are marked as not available.

The proposal under decision: fine-tune the teacher (a strong LLM agent) for one epoch on the student's own successful task episodes so that the teacher acts in the student's style, then distil again from that teacher.

---

## Key question 1 — Capacity gap: is a stronger teacher a worse teacher for a small student?

### Takeaway
Yes, repeatedly measured: past some size, a larger or more accurate teacher gives an equal or worse student, in vision (0.2–0.7 points), in LM pre-training distillation (a 3B student is best taught by a 7B teacher, not 13B or 70B), and in on-policy LLM distillation (a same-size RL-improved teacher moved the student +7.7 points where a 3.5× larger teacher moved it +0.75). The effect is real but small in classification; it is larger where the student must reproduce long sequences.

### Cited Findings

**Cho & Hariharan 2019 [Vision]**
- ImageNet, ResNet18 student, top-1 error: trained from scratch 30.24%; distilled from ResNet18 30.57%, from ResNet34 30.79%, from ResNet50 30.95%. The student gets worse as the teacher gets bigger, and all three are worse than no distillation — [Cho & Hariharan 2019](https://arxiv.org/abs/1910.01348)
- CIFAR-10, WRN16-1 student error by teacher width: WRN16-2 7.61%, WRN16-3 7.68%, WRN16-4 7.73%, WRN16-6 7.93%, WRN16-8 8.03% (teacher error falls 6.27% → 4.41% over the same range). WRN28-1 student: best with WRN28-3 teacher (6.95%), worst with WRN28-8 (7.23%) — [Cho & Hariharan 2019](https://arxiv.org/abs/1910.01348)
- Paper's words: "as the teacher becomes larger and more accurate, the student becomes less accurate"; cause given: "the student is unable to find a solution in its space that corresponds well to the largest teacher"; the student–teacher disagreement rate rises with teacher size (WRN16-1 student: 6.32% → 7.01% test KD error from WRN16-3 to WRN16-8) — [Cho & Hariharan 2019](https://arxiv.org/abs/1910.01348)
- Remedy that worked: stop the teacher's training early (a less-converged teacher). ImageNet ResNet18 student: 30.57 → 29.01% (ResNet18 teacher), 30.79 → 29.16% (ResNet34), 30.95 → 29.35% (ResNet50); early-stopped teachers beat the scratch baseline (30.24%). CIFAR-10 WRN28-1 student: 6.95 → 6.54% with an early-stopped WRN28-3 — [Cho & Hariharan 2019](https://arxiv.org/abs/1910.01348)
- Remedy that did not work: chains. CIFAR-10 large→medium→small 7.99% vs medium→small 7.68% vs large→small 8.03%. "Sequential distillation cannot help make large models better teachers." — [Cho & Hariharan 2019](https://arxiv.org/abs/1910.01348)

**Mirzadeh et al. 2020, Teacher Assistant KD [Vision]**
- Student accuracy first rises and then falls as teacher size grows (2-layer CNN student, teachers of 4–10 layers; values only in a figure) — [Mirzadeh et al. 2020](https://arxiv.org/abs/1902.03393)
- Inserting a mid-size "teacher assistant" between teacher and student: plain CNN (S=2, TA=4, T=10) CIFAR-10 no-KD 70.16 / direct KD 72.57 / TAKD 73.51; CIFAR-100 41.09 / 44.57 / 44.92; ResNet (S=8, TA=20, T=110) CIFAR-10 88.52 / 88.65 / 88.98; CIFAR-100 61.37 / 61.41 / 61.82; ImageNet ResNet (S=14, TA=20, T=50) 65.20 / 66.60 / 67.36. Gain of the assistant over direct KD: +0.3 to +0.9 points — [Mirzadeh et al. 2020](https://arxiv.org/abs/1902.03393)
- The best assistant is the one closest to the student: TA=4 beats TA=6 and TA=8 for the 2-layer student (CIFAR-10 73.51 vs 73.15 vs 72.75) — [Mirzadeh et al. 2020](https://arxiv.org/abs/1902.03393)
- The two papers agree on the fact and differ on chains: Cho & Hariharan's chain (7.99%) was slightly better than large→small (8.03%) but worse than simply using the medium teacher (7.68%) — [Cho & Hariharan 2019](https://arxiv.org/abs/1910.01348); [Mirzadeh et al. 2020](https://arxiv.org/abs/1902.03393)

**Later work [Vision]**
- DIST (Huang et al., NeurIPS 2022): with a stronger teacher the prediction discrepancy between teacher and student is more severe, and exact KL matching "would disturb the training"; a correlation-based (relation-matching) loss is proposed instead — [Huang et al. 2022](https://arxiv.org/abs/2205.10536)
- A weak or even badly trained teacher still helps: CIFAR-100 MobileNetV2 68.38 → 70.65 when distilled from a ResNet18 with only 15.48% accuracy, → 71.45 from a 45.82%-accurate ResNet50; the authors read KD as a learned label-smoothing regulariser — [Yuan et al. 2020](https://arxiv.org/abs/1909.11723)

**Language models [LLM]**
- "Law of capacity gap" (Zhang et al., ACL 2025): a 3B student distilled from LLaMA2-7B / 13B / 70B scores MMLU 28.51 / 26.82 / 26.91, GSM8K 8.11 / 5.31 / 3.56, HumanEval 10.98 / 10.37 / 7.32, BBH 31.61 / 30.01 / 28.55. The fitted rule: best teacher ≈ 2.5× the student's size (student ≈ 40% of teacher) — [Zhang et al. 2025](https://arxiv.org/abs/2311.07052)
- Distillation Scaling Laws (Apple/Oxford, 2025; 143M–12.6B models, up to 512B tokens): "a stronger teacher produces a worse student"; student cross-entropy "decreases to an optimum and then increases with increasing teacher size" (U-shape). The gap is "a gap in learning capacity (both hypothesis space and ability to optimize) between the teacher and student, and not only about their relative sizes" — [Busbridge et al. 2025](https://arxiv.org/abs/2502.08606)
- TAID (Sakana AI, 2025): fixed 70M Pythia student, teachers 410M–6.9B; with plain KL / reverse-KL the student's score is inconsistent as the teacher grows, with TAID it improves monotonically (figure only) — [Shing et al. 2025](https://arxiv.org/abs/2501.16937)
- On-policy distillation (teacher scores the student's own samples), Oct 2026 preprint: with larger teachers the distillation loss stalls — average final loss reduction 25.1% after 200 updates vs 96.2% with a same-size teacher made by RL from the student's own base model. Qwen3-4B student, code: Qwen3-14B teacher +0.75 points (13.0% of the teacher–student gap recovered) vs Qwen3-4B-RL-Code teacher +7.70 points (77.4%). R1-Distill-1.5B student, math: 7B teachers +6.27 and +2.80 points vs JustRL-1.5B teacher +12.03 points. The teachers differ in training history as well as size, and the authors say the cause is not established — [Zhao et al. 2026](https://arxiv.org/abs/2610.11247)
- Same paper: supervised fine-tuning on the teacher's responses before on-policy distillation did not fix the stall (40.2% vs 42.7% for direct OPD with R1-Distill-7B; 22.6% vs 22.7% with Qwen3-4B) — [Zhao et al. 2026](https://arxiv.org/abs/2610.11247)
- Not always: OpenThoughts (ICLR 2026) found the better teacher was the *weaker* benchmark scorer — "Models with better performance are not necessarily better teachers"; Qwen2.5-7B student on 31.6k examples averaged 44.2 with QwQ-32B data vs 42.3 (code-task data) and 41.6 (math-task data) with DeepSeek-R1 data, although R1 beats QwQ by 9, 8 and 23 points on CodeElo, GPQA Diamond and JEEBench — [Guha et al. 2025](https://arxiv.org/abs/2506.04178)

### Inferences
- The capacity gap is a property of distance between teacher and student distributions, not of parameter count alone (Busbridge et al. state this; Zhao et al.'s same-size RL teachers show it). That is the premise of the proposal, and it is well supported.
- For a ~4B student the 2.5× rule points to a ~10B teacher for pre-training-style distillation; a much larger agent as teacher is on the "too far" side of the U-curve by that rule. The rule was fitted on logit distillation of pre-training text, not on agent episodes.
- The single remedy that worked in Cho & Hariharan (a less-converged teacher) and in Mirzadeh (a teacher nearer the student's size) both move the teacher toward the student. Neither uses any information from the student itself.

### Gaps
- No capacity-gap sweep exists for coding agents (same student, teachers of several sizes, SWE-style tasks). One company blog reports teacher strength was "secondary during early scaling" when distilling a 24B coding agent (≈60% SWE-bench Verified) into Qwen2.5-Coder students (7B 32.8%, 14B 49.8%, 32B 52.4% pass@1 from 100k filtered trajectories), without publishing the ablation — [LogicStar SWE-Star blog](https://logicstar.ai/blog/swe-star) (not peer-reviewed).
- Mirzadeh's teacher-size curve and TAID's teacher-size curve are figure-only; exact values not extracted.
- DIST's ImageNet numbers were not verified first-hand and are omitted.

---

## Key question 2 — Student-friendly / student-aware teachers: how is the teacher changed, and what does the student gain?

### Takeaway
Every published method that trains the teacher with student information improves the student, but by 0.5–3.7 points in classification, and in every case the teacher keeps its own task objective while being pulled toward the student; none makes the teacher imitate the student. The largest gains are in imitation learning with a real information gap (+8 to +27 points success), where the teacher is penalised for acting in ways the student cannot follow.

### Cited Findings

**SFTN — Park et al. 2021 [Vision]**
- How: the teacher is trained from the start with "student branches" (blocks of the student architecture attached to teacher features); loss = teacher cross-entropy + KL between each branch and the teacher + branch cross-entropy. The student's architecture is used, not a trained student's outputs — [Park et al. 2021](https://arxiv.org/abs/2102.07650)
- CIFAR-100 student accuracy, standard teacher → SFTN teacher (plain KD): WRN40-2→WRN16-2 75.46 → 76.25 (+0.79); resnet32x4→ShuffleV2 75.25 → 78.07 (+2.82); resnet32x4→ShuffleV1 74.26 → 77.93 (+3.67); ResNet50→VGG8 73.82 → 74.92 (+1.10); resnet32x4→resnet8x4 73.39 → 76.09 (+2.70). Average over distillation methods +1.58 points. ImageNet ResNet50→ResNet34: 73.55 → 74.14 (+0.59) — [Park et al. 2021](https://arxiv.org/abs/2102.07650)
- The SFTN teacher is closer to the student: mean KL between them 0.84 → 0.39, CKA 0.89 → 0.96 (resnet32x4→ShuffleV2). The teacher's own accuracy did not fall (e.g. 79.25 → 79.58); and "higher teacher accuracy does not necessarily lead to better student models" — [Park et al. 2021](https://arxiv.org/abs/2102.07650)

**ProKT — Shi et al. 2021 [Vision, NLP-cls]**
- How: teacher and student are updated in alternation; the teacher's loss is (1−λ)·cross-entropy to labels + λ·cross-entropy to the *student's current distribution*, "explicitly bounding the KL divergence between the teacher distribution and student distribution"; λ sets how hard the teacher is for the student — [Shi et al. 2021](https://arxiv.org/abs/2107.09305)
- CIFAR-100, gain over plain KD: +0.07 to +1.97 points across six pairs (e.g. ResNet50→MobileNetV2 67.35 → 69.32; resnet32x4→ShuffleNetV1 74.07 → 75.79). GLUE, 6-layer BERT: SST-2 90.8 → 93.3, MNLI-m 81.6 → 82.9, QNLI 88.9 → 89.7 — [Shi et al. 2021](https://arxiv.org/abs/2107.09305)
- Cost: "the performance of teacher model in ProKT deteriorates" because of the constraint from the student; the student still improves — [Shi et al. 2021](https://arxiv.org/abs/2107.09305)

**MetaDistil — Zhou et al. 2022 [NLP-cls, Vision]**
- How: bi-level. A copy of the student takes one distillation step; its loss on a held-out "quiz" batch is back-propagated through that step into the teacher; then the real student learns from the updated teacher — [Zhou et al. 2022](https://arxiv.org/abs/2106.04570)
- GLUE test, 6-layer BERT vs plain KD: MNLI 82.8 → 83.8, QNLI 88.9 → 90.2, SST-2 91.8 → 93.5, RTE 65.3 → 67.2. CIFAR-100: only on par with CRD (ResNet-56→ResNet-20 71.25 vs KD 70.66 vs CRD 71.16) — [Zhou et al. 2022](https://arxiv.org/abs/2106.04570)
- The teacher moves toward the student (more similar logits after 91% of meta-updates in the first half of training) and its own accuracy decays: "Starting from step 8,000, the teacher model underperforms the student while the student's accuracy keeps increasing"; "a model with the best accuracy is not necessarily the optimal teacher". Memory cost 11.4 GB vs 4.2 GB — [Zhou et al. 2022](https://arxiv.org/abs/2106.04570)

**LGTM — Ren et al., ACL 2023 [NLP-cls]**
- How: the teacher's loss weights each training sample by its "distillation influence" (how much distilling that sample improves the student on a held-out batch), plus the teacher's own label loss — [Ren et al. 2023](https://arxiv.org/abs/2305.09651)
- GLUE test average, 6-layer BERT (teacher 84.2): KD 81.6, TAKD 81.6, RCO 81.7, MetaDistil 81.8, DML 82.2, ProKT 82.5, **LGTM 83.4** (+1.8 over KD). Teacher accuracy "keeps improving for LGTM, but drops quickly for Meta Distill" — [Ren et al. 2023](https://arxiv.org/abs/2305.09651)

**Student-Informed Teacher Training — Messikommer et al., ICLR 2025 [IL]**
- Problem: an RL teacher with privileged state; the student sees only images and "might be unable to imitate the teacher's behavior due to partial observability" — [Messikommer et al. 2025](https://arxiv.org/abs/2412.09149)
- How: the teacher keeps its task reward (PPO) and gets (a) a reward penalty λ₁·KL(teacher ‖ proxy-student) for visiting states where the student would disagree and (b) a KL gradient term in the policy update. A proxy student network predicts the student's actions from teacher observations; teacher and student share the action decoder; teacher, student and proxy are trained together — [Messikommer et al. 2025](https://arxiv.org/abs/2412.09149)
- Results (student success rate): vision quadrotor obstacle avoidance BC 0.05, DAgger 0.08, best prior baseline 0.35, teacher without alignment 0.38, **with alignment 0.46** (all teachers > 0.98). Vision manipulation: BC 0.16, DAgger 0.34, best baseline 0.63, without alignment 0.61, **with alignment 0.88** — [Messikommer et al. 2025](https://arxiv.org/abs/2412.09149)
- What the teacher learned: behaviours the student can copy — it turns the camera toward the flight direction, keeps the arm from hiding the drawer handle. Ablation: reward penalty alone without the KL gradient 0.47; no shared decoder 0.62. The paper's text and table disagree on some figures (text says 0.77 and "17%" where the table gives 0.88 and a 27-point gap) — [Messikommer et al. 2025](https://arxiv.org/abs/2412.09149)

**Online / mutual distillation [Vision]**
- Deep Mutual Learning: two networks trained together, each matching the other. CIFAR-100 ResNet-32 student: alone 68.99, distilled from a pre-trained WRN-28-10 69.48, mutual learning with WRN-28-10 70.73; with MobileNet as partner 69.12 (static) vs 71.10 (mutual). Market-1501 MobileNet mAP: static teacher 49.11 vs mutual 52.87. The large network also gains (WRN-28-10 78.69 → 80.28 with a MobileNet partner) — [Zhang et al. 2018](https://arxiv.org/abs/1706.00384)
- Reversed KD: a teacher trained on a *weaker student's* soft outputs improves — CIFAR-100 ResNet18 75.87 → 77.28 taught by MobileNetV2; ResNeXt29 81.03 → 81.62 taught by ResNet18 — [Yuan et al. 2020](https://arxiv.org/abs/1909.11723)
- Meta Pseudo Labels: the teacher is updated by the student's performance on labelled data; 90.2% ImageNet top-1, +1.6 over prior state of the art — [Pham et al. 2021](https://arxiv.org/abs/2003.10580)

**Generative LLMs [LLM]**
- PromptKD (EMNLP 2024 Findings): the teacher stays frozen except a soft prompt (0.0007% of parameters). The prompt is trained on **student-generated responses** with reverse KL between prompted teacher and student, plus a regulariser keeping the prompted teacher near the unprompted one (weight decays 1 → 0). GPT-2 XL → GPT-2 Base (120M) ROUGE-L, PromptKD vs MiniLLM vs plain KD: Dolly 25.6 / 24.2 / 22.6; S-NI 26.8 / 25.1 / 18.0; UnNI 28.9 / 26.2 / 20.1 — [Kim et al. 2024](https://arxiv.org/abs/2402.12842)
- PromptKD teacher after adaptation: closer to the student (validation KL 1.0261 vs 1.0631 for GPT-2) and, with the smallest student, worse on its own (ROUGE-L 26.89 vs 29.70; unchanged for OPT 31.93 vs 31.60 and Llama 35.17 vs 35.12): "the teacher is adversely affected by the low level of the student". Exposure-bias error stayed near zero through generation — [Kim et al. 2024](https://arxiv.org/abs/2402.12842)
- TAID: no change to the teacher's weights; the *target* is an interpolation of the student's own logits and the teacher's, starting near the student (t ≈ 0.2–0.4) and moving to the teacher. MT-Bench, TAID vs KL: Phi-3-mini→TinyLlama 4.05 vs 2.71; Llama-2-7b→TinyLlama 4.27 vs 3.99; StableLM-Zephyr-3B→Pythia-410M 3.05 vs 2.74 — [Shing et al. 2025](https://arxiv.org/abs/2501.16937)
- Teacher explanations personalised to the student (teacher is shown a few of the student's own answers, no training): StrategyQA, Flan-T5-Large student, Flan-T5-XL teacher, 20% of items explained: student alone 58.51, unpersonalised teacher 67.83, personalised 69.28 (peak 72.63 vs 71.32) — [Saha et al. 2023](https://arxiv.org/abs/2306.09299)

### Inferences
- Common design across SFTN, ProKT, MetaDistil, LGTM, PromptKD, Messikommer: (teacher's own task loss) + (a term pulling the teacher toward what the student can represent). Where the task loss is weak or absent the teacher's quality decays (MetaDistil after 8k steps, ProKT, PromptKD with the 120M student). The proposal as stated has only the pull term (supervised fine-tuning on student episodes) and no term that keeps the teacher's task skill.
- Reported gains in classification are 0.5–3.7 points and several come from single runs; they are evidence of direction, not of a large effect.
- The methods that work adapt the teacher *during* the student's training (ProKT, MetaDistil, LGTM, DML, Messikommer). A one-off adaptation before distilling is the SFTN and PromptKD pattern; SFTN used the student's architecture only, PromptKD used the student's samples.

### Gaps
- No ablation in PromptKD isolates "student-friendly teacher vs untouched teacher" with everything else equal; MiniLLM (same reverse-KL family, fixed teacher) is the nearest comparison.
- Not checked: SoTeacher, Generic Teacher Networks, Interactive KD, Speculative KD, Warmup-Distill, MPDistil — relevant titles known, no numbers retrieved in this pass.
- None of these methods has been run on a multi-turn tool-using agent.

---

## Key question 3 — LLM-specific evidence: do small LLMs learn better from shorter reasoning, weaker teachers, or teacher output chosen to fit them?

### Takeaway
Yes for students up to about 3B: they score 3–7 points higher on math when trained on short reasoning or a small teacher's output than on long reasoning or a large teacher's, and a mix (1 part long/large to 4 parts short/small) beats either alone by 2–6 points. Around 3–4B the large-vs-small-teacher effect is close to zero while the long-vs-short effect remains, and choosing teacher trajectories by the student's own likelihood adds 1.4–1.8 points for 1.5B/3B agents.

### Cited Findings

**"Small Models Struggle to Learn from Strong Reasoners" (Li et al., 2025) [LLM, math]**
- Long vs short reasoning as training data (long from QwQ-32B-Preview, short from Qwen2.5-32B-Instruct; average of MATH, GSM8K, AIME, AMC, OlympiadBench): Qwen2.5-0.5B 14.8 vs 19.5; 1.5B 27.0 vs 34.2; **3B 40.3 vs 43.4**; 7B 48.9 vs 47.2; 14B 59.2 vs 54.3; 32B 73.0 vs 59.3. Llama-3.2-1B 15.8 vs 19.5; Llama-3.2-3B 32.5 vs 33.1; Llama-3.1-8B 35.2 vs 31.5. The sign flips between 3B and 7B — [Li et al. 2025](https://arxiv.org/abs/2502.12143)
- Large vs small teacher (Qwen2.5-72B vs Qwen2.5-3B, similar output length ≈ 433 vs 441 tokens): Qwen2.5-0.5B 16.9 vs 20.4; 1.5B 32.2 vs 33.0; **3B 39.7 vs 39.4**; 7B 48.9 vs 42.3; Llama-3.2-1B 16.5 vs 18.5; Llama-3.2-3B 32.8 vs 31.2 — [Li et al. 2025](https://arxiv.org/abs/2502.12143)
- Mix Distillation, Qwen2.5-3B: long only 40.3, short only 43.4, **Mix-Long (1:4) 45.9**; large teacher only 39.7, small only 39.4, **Mix-Large 45.8**. MATH: 56.2 / 61.0 / 64.7 (Mix-Long). DeepSeek-R1-32B long reasoning alone gave 33.5. The text claims "more than 8 points on MATH and AMC"; the table shows +8.5 MATH and +7.5 AMC — [Li et al. 2025](https://arxiv.org/abs/2502.12143)
- Asking the large teacher to simplify did **not** close the gap: with a prompt telling Qwen2.5-72B to simplify its reasoning for the student, the small teacher still won — 0.5B 0.161 (simplified large) vs 0.204 (small); 1.5B 0.296 vs 0.330; 3B 0.382 vs 0.394. "the fundamental issue lies in the inherent distribution mismatch between large and small models", which "cannot be fully addressed through prompting teacher models alone" — [Li et al. 2025](https://arxiv.org/abs/2502.12143)
- Mechanism evidence: small students give higher perplexity to long / large-teacher text (Qwen-0.5B: 2.237 long vs 1.278 short; 1.246 large-teacher vs 1.217 small-teacher), the gap shrinks with student size; the tokens most shifted by training are style words ("wait", "But", "Let"). A maths-specialised 1.5B student showed a smaller gap than a general one — [Li et al. 2025](https://arxiv.org/abs/2502.12143)

**Long reasoning harms small models at low dose [LLM, math]**
- "Long CoT Degradation" (Luo et al., EMNLP 2025; Qwen2.5 0.5–14B, Llama 3.x 1–8B, Gemma-3-1B; AIME24/AMC23/MATH500): models ≤3B trained on 8k long-reasoning examples "lose up to 75% of their original performance". Gemma-3-1B fell to about 25% of its baseline after 8k examples and was still below baseline after 220k (≈24% → 15%); Qwen2.5-0.5B 14% → 11% after 220k; Qwen2.5-14B dipped 50 → 45% at 8k and recovered past baseline at 16k (66% at 32k) — [Luo et al. 2025](https://arxiv.org/abs/2506.07712)
- Cause given: the model picks up the surface pattern first (reflection in under 5% → about 75% of answers after 8k examples), outputs lengthen (≈600 → 3,600 tokens for Qwen2.5-7B on an arithmetic task) and errors accumulate over the longer output. RL started from the 8k-fine-tuned checkpoint "consistently yields lower accuracy and longer responses" than RL from the base model; RL from a 128k checkpoint was better — [Luo et al. 2025](https://arxiv.org/abs/2506.07712)
- Phi-4-mini (3.8B): fine-tuning directly on small strong-reasoner sets lowered scores — base AIME/MATH-500/GPQA 10.0 / 71.8 / 36.9; +LIMO 6.7 / 57.8 / 24.8; +S1K 3.0 / 47.0 / 26.3. The four-stage recipe (large-scale DeepSeek-R1 reasoning data, then curated fine-tuning, preference training on rejected samples, RL with verified reward) reached 57.5 / 94.6 / 52.0, above DeepSeek-R1-Distill-Qwen-7B (53.3 / 91.4 / 49.5). "SLMs, due to their limited capacity, require substantially more carefully designed data and training strategies" — [Xu et al. 2025, Phi-4-Mini-Reasoning](https://arxiv.org/abs/2504.21233)

**Choosing teacher data by the student's own likelihood [LLM, Agent]**
- SmartAD (ACL 2026 Findings; teacher Qwen2.5-32B agent, students Qwen2.5-1.5B and 3B; HotpotQA + MATH training, 9 benchmarks): sample 10 correct teacher trajectories per task and keep the one with the lowest per-turn negative log-likelihood under the *untrained student*. Selection alone: 1.5B 24.19 → 25.60 (+1.41), 3B 30.92 → 32.68 (+1.76). Full method (plus heavier loss weight on action and final-answer tokens): 28.42 (+4.23) and 34.00 (+3.08) — [Tang & Zhao 2026](https://aclanthology.org/2026.findings-acl.1349.pdf)
- SmartAD control (3B): lowest-likelihood-cost trajectory 32.68, median 30.95, highest 31.13. Trajectories the student finds likelier have fewer tool calls — "more concise and operationally simpler trajectories that are easier for a small model to imitate and execute". Noise caution from the paper's own table: 10 candidates 32.68, 5 candidates 30.16, 1 candidate 30.92, 15 candidates 32.47 — [Tang & Zhao 2026](https://aclanthology.org/2026.findings-acl.1349.pdf)
- Local naturalness (Just et al., 2025): among traces from several teachers, pick per prompt the one with the highest student log-probability measured sentence-by-sentence over a short window; whole-sequence log-probability fails (it preferred Qwen3-32B data, which gave the worst student). Qwen2.5-7B student: random 0.407, whole-sequence 0.412, local 0.440. Qwen2.5-32B student: 0.651 / 0.632 / 0.726 — [Just et al. 2025](https://arxiv.org/abs/2510.03988)

**Agent distillation into small models [Agent]**
- Kang et al. (NeurIPS 2025; teacher Qwen2.5-32B agent with retrieval and code, ≈2,000 correct trajectories, LoRA 2 epochs; 8 benchmarks): average accuracy 3B student — reasoning-only distillation 27.72, agent distillation 33.60, plus teacher-side prompt fix 34.49, plus test-time action voting 36.60; teacher agent 46.00. Phi-4-mini 3.8B: 27.41 / 31.52 / 34.58 / 35.79. 7B: 33.54 / 39.85 / 42.26 / 42.68 — [Kang et al. 2025](https://papers.nips.cc/paper_files/paper/2025/file/99263f9bf46874e2b8b7f104b5063864-Paper-Conference.pdf)
- Kang et al.'s teacher-side change ("first-thought prefix"): the teacher's agent trajectory is started from the first step of its ordinary step-by-step answer, so the trajectories stay in the style both models were instruction-tuned on; no fine-tuning. Effect on the student: +0.75 (0.5B), +1.05 (1.5B), +0.89 (3B), +2.41 (7B), +3.06 (Phi-4-mini) average points. Without it, "naive distillation degrades the performance of distilled 3B agent on most [MATH] levels" — [Kang et al. 2025](https://papers.nips.cc/paper_files/paper/2025/file/99263f9bf46874e2b8b7f104b5063864-Paper-Conference.pdf)
- SCoRe (Lyu et al., 2025): the student writes the trajectory, the teacher corrects only the first error, the student continues; then short-horizon RL from the verified prefix. Qwen2.5-7B student, 72B teacher, 8 reasoning/QA tasks: copying teacher trajectories 43.0, SCoRe data 46.1, SCoRe + RL 52.3; teacher 51.1. Deep-search tasks (Qwen3-8B): 22.8 → 30.5. Reason given for copying failing: "smaller models often fail to reproduce the teacher's logical decomposition" — [Lyu et al. 2025](https://arxiv.org/abs/2509.14257)
- Personalised distillation for code (EMNLP 2023): the student attempts each problem, the teacher (ChatGPT) repairs the student's own wrong solution, and the student trains on those repairs. HumanEval pass@1 +7 points to 36.4% (CodeGen-mono-16B) and +12.2 points to 45.8% (StarCoder), beating standard distillation with one third of the data (2.5–3k examples) — [Chen et al. 2023](https://arxiv.org/abs/2310.18628)
- Persistent Teacher Anchoring (Sept 2026 preprint): the student proposes each span, the teacher accepts or corrects it. Qwen3-32B → Qwen3-1.7B retrieval agent 34.59 vs 32.07 for on-policy KD + RL (+2.52); vision agent 70.00 vs 67.20 — [Park et al. 2026](https://arxiv.org/abs/2609.04773)
- Dose context: distillation's edge over plain fine-tuning is largest at small data (up to +5 points at 10k samples; Llama-3.2-3B 26.92 → 29.31) and vanishes at 150k+ unless the teacher knows more than the data (SFT 51.57 vs GKD 51.52) — [Liu et al. 2026](https://arxiv.org/abs/2606.22942)

### Inferences
- For a ~4B student the published sign of the "large teacher" effect is near zero (Qwen2.5-3B +0.3, Llama-3.2-3B +1.6) and of the "long reasoning" effect is negative (−3.1, −0.6). The harmful ingredient at this size is length and style of the teacher's text more than the teacher's strength.
- A style fix applied at the prompt level failed (simplify-prompt experiment); fixes that used the student's own distribution to choose or produce the training text worked (SmartAD selection, local naturalness, SCoRe, personalised distillation, Mix). That favours changing *which* teacher text the student sees over asking the teacher to behave differently.
- The cheapest tested stand-in for "a teacher in the student's style" is: several teacher episodes per task, keep the one the student finds most likely (+1.4 to +1.8 points, 1.5–3B agents). It needs no teacher training.
- Kang et al. and Phi-4-mini-reasoning show a 3–4B student does learn from a far stronger teacher when dose is large and data are filtered; the failures are at small dose with long outputs.

### Gaps
- All LLM numbers above are maths, multi-hop QA or HumanEval. No paper measured long-chain or many-step teacher style hurting a small student on repository-level coding agents.
- "Through the Valley" did not test Gemma-3-4B; its 3B curves are figure-only.
- Zhao et al. 2026 and Tang & Zhao 2026 report single runs without confidence intervals; differences of about 1 point are within the noise visible in their own tables.
- Li et al. 2026 (arXiv 2604.13016), cited by [Xu et al. 2026](https://arxiv.org/abs/2607.26057) for "Distillation gains shrink when teacher and student reasoning patterns are incompatible", was not read first-hand.

---

## Key question 4 — Is there a published case of fine-tuning the teacher on the student's own (successful) outputs before distilling?

### Takeaway
No. Nothing found fine-tunes a teacher by supervised imitation of the student's outputs or successful episodes and then distils from it. The closest published method (SPTA, Nov 2026) trains the teacher *on* student-written prefixes but with a task reward, and says explicitly that the teacher should not imitate the student; it gains +3.0 to +3.8 points on maths in two of three settings and +0.8 in the third.

### Cited Findings

**Closest analogue 1 — SPTA: teacher adapted on student prefixes with a task reward [LLM, math, on-policy distillation]**
- Problem measured: a teacher's accuracy collapses when it must continue from the student's partial answers. Qwen3-4B teacher: 60.99% from a clean prompt, 28.91% continuing from the first 50% of a student rollout, 22.36% from 90%. DeepSeek-R1-Distill-Qwen-7B: 46.63 / 37.08 / 36.51. "a teacher's strong standalone performance does not guarantee reliable guidance on student-generated prefixes" — [Zhang et al. 2026, SPTA](https://arxiv.org/abs/2611.03133)
- Method: collect student rollouts, cut each at a random point (1–90%), train the teacher with GRPO and a binary final-answer reward to finish them correctly (loss only on the teacher's continuation); freeze; run ordinary on-policy distillation. "the teacher learns to recover from student-induced states rather than imitate the student's reasoning." "SPTA changes the teacher, not the distillation objective." — [Zhang et al. 2026, SPTA](https://arxiv.org/abs/2611.03133)
- Student results (average of AIME24/25, AMC23, HMMT24/25, 16 samples): Qwen3-4B teacher → Qwen3-4B-Base student: plain OPD 31.52, teacher adapted by ordinary task RL 31.97, **SPTA 35.30** (+3.78). R1-Distill-7B → R1-Distill-1.5B: 30.20 / 32.36 / **33.23** (+3.03; the student before distillation scored 29.58). JustRL-1.5B → R1-Distill-1.5B: 41.97 → 42.79 (+0.82). A second round (new student prefixes, both models warm-started) added +1.27 — [Zhang et al. 2026, SPTA](https://arxiv.org/abs/2611.03133)
- Effect on the teacher: accuracy on student prefixes rose (Qwen3-4B at 50%: 28.91 → 49.88; at 90%: 22.36 → 47.68); clean-prompt accuracy fell for one teacher (60.99 → 54.39) and rose for the other (46.63 → 49.14) — [Zhang et al. 2026, SPTA](https://arxiv.org/abs/2611.03133)
- Stated limits: maths only, teachers of 1.5–7B, single runs; "small differences such as the 0.82-point gain in configuration (3) should not be read as established improvements"; no control using teacher-written or unrelated prefixes — [Zhang et al. 2026, SPTA](https://arxiv.org/abs/2611.03133)

**Closest analogue 2 — PromptKD: teacher prompt tuned on student samples [LLM]**
- The only trained part of the teacher (a soft prompt) is fitted on student-generated responses with a KL to the student, regularised toward the original teacher; gains +1.4 to +2.7 ROUGE-L over the fixed-teacher reverse-KL method for a 120M student; the teacher's own score fell 29.7 → 26.9 in that case — [Kim et al. 2024](https://arxiv.org/abs/2402.12842)

**Closest analogue 3 — "teacher correction": teacher fine-tuned on the distillation data (not on student outputs) [LLM]**
- Minitron (NVIDIA): "a lightweight (∼100B tokens) fine-tuning of the teacher model to adapt to the new distillation dataset" before distilling Llama-3.1-8B → 4B and Mistral-NeMo-12B → 8B; reported effect: over 6% lower LM validation loss for the student — [Sreenivas et al. 2024](https://arxiv.org/abs/2408.11796)
- Independent repeat: 300M student, 8B teacher, zero-shot score — no distillation 40.1, distillation without adapting the teacher 40.2, with adapted teacher 41.1 — [Anshumann et al. 2025](https://arxiv.org/abs/2503.16870)

**Closest analogue 4 — a same-family teacher that already "speaks like the student" [LLM, on-policy distillation]**
- Teachers produced by RL from the student's own base model gave 96.2% distillation-loss reduction and +7.70 / +12.03 points, against 25.1% and +0.75 to +6.27 points for larger teachers from a different training line — [Zhao et al. 2026](https://arxiv.org/abs/2610.11247)

**Closest analogue 5 — teacher made student-like during training, classification [Vision, NLP-cls]**
- ProKT (teacher's loss includes cross-entropy to the student's current distribution), MetaDistil (teacher updated through the student's quiz loss), SFTN (student branches in the teacher), LGTM — gains 0.5–3.7 points; see key question 2 — [Shi et al. 2021](https://arxiv.org/abs/2107.09305); [Zhou et al. 2022](https://arxiv.org/abs/2106.04570); [Park et al. 2021](https://arxiv.org/abs/2102.07650); [Ren et al. 2023](https://arxiv.org/abs/2305.09651)
- A teacher trained on a weaker student's outputs is not necessarily damaged in classification: ResNet18 75.87 → 77.28 on CIFAR-100 when taught by MobileNetV2 — [Yuan et al. 2020](https://arxiv.org/abs/1909.11723)

**Related evidence on a strong model trained on a weak model's outputs [LLM]**
- Strong models fine-tuned on labels from a weak model "consistently perform better than their weak supervisors" yet stay well short of their own full capability — [Burns et al. 2023](https://arxiv.org/abs/2312.09390)

**Why the teacher's view of student text matters [LLM, on-policy distillation]**
- Teacher scores become "unreliable on prefixes that are common under the student but uncommon for the teacher"; a teacher can even fail to penalise a student's repetition loop. Fixes that restrict the comparison to the teacher's top-K tokens raised a Qwen2.5-7B student from 36.4 to 41.7 average maths pass@1 and WebShop success from 50.0% to 57.8% (1.5B student) — [Fu et al. 2026](https://arxiv.org/abs/2603.25562)
- Weighting each stored student trajectory by how well it agrees with training on teacher-solved problems: Qwen3-8B → Qwen3-4B, 55.0 (all kept) vs 55.5 (teacher-failed dropped) vs 57.1 (weighted) — [Ai et al. 2026](https://arxiv.org/abs/2609.18321)

### Inferences
- The proposal is new as stated. Its nearest tested relative, SPTA, shares the first half (use the student's own rollouts to adapt the teacher, one-off, before distilling) and differs in the second half: SPTA rewards the teacher for solving from the student's states; the proposal trains the teacher to reproduce the student's successful episodes.
- What the published analogues share and the proposal lacks: an explicit term that holds the teacher's skill (task reward in SPTA and Messikommer; label loss in ProKT/SFTN/LGTM; regulariser to the original teacher in PromptKD). Without one, measured outcomes include a teacher that drops below the student (MetaDistil) and a 6.6-point loss of clean accuracy even with the reward (SPTA, Qwen3-4B).
- Training only on *successful* student episodes is reward-filtered imitation of the student's policy, so it does carry a task signal, but only on tasks the student already solves; it says nothing about how to act in the student's style on tasks the student fails. SPTA's design (continue student prefixes, reward on outcome, include failed rollouts' prefixes) covers that region.
- Two readings of "teacher in the student's style" get support: (a) the teacher scores student-written text more reliably (SPTA; Fu et al.), which matters for on-policy distillation where the teacher grades the student's tokens; (b) the teacher's own episodes become likelier under the student (SmartAD, Li et al.), which matters for cross-entropy on teacher episodes. No paper tests whether supervised fine-tuning on student successes delivers either.
- Predicted size if it works like its relatives: +1 to +4 points on the student, with single-run noise of about 1 point in the supporting papers.

### Gaps
- No published experiment fine-tunes a teacher by cross-entropy on student episodes and then distils. Search terms tried: student-aware / student-friendly teacher, teacher adaptation, teacher fine-tuned on student trajectories / outputs / rollouts, on-policy distillation failure modes.
- Zhu et al. 2026 ("The many faces of on-policy distillation", cited by SPTA as the source of RL-adapted teachers) was not located.
- SPTA is a four-week-old preprint with single runs and no agent or coding task.
- No evidence on whether one epoch of fine-tuning on a weaker model's episodes changes a strong agent's tool habits without lowering its solve rate.

---

## Key question 5 — Imitation-learning view: the "imitation gap" and what fixes it

### Takeaway
When the teacher acts on information or ability the student lacks, pure imitation gives the student the teacher's behaviour averaged over what the student cannot tell apart, which can be worse than learning from reward alone. Three remedies are shown to work: mix in reward and trust the teacher only where the student can follow it (ADVISOR, TGRL), learn on the student's own states with correction (on-policy methods), and constrain the teacher to student-imitable behaviour while it still optimises the task (Messikommer et al.).

### Cited Findings
- Definition: "We call the discrepancy between the teacher's and student's policy the imitation gap." Under imitation the student converges to the teacher's policy averaged over all states the student cannot distinguish — [Weihs et al. 2021, ADVISOR](https://arxiv.org/abs/2007.12173)
- Size of the failure: PoisonedDoors — imitation −0.59, imitation then RL −0.17, ADVISOR 1.0 (max 1); warm-starting RL with imitation can be worse than RL from scratch. MiniGrid LavaCrossing "once switch": all other methods 0.00–0.05, ADVISOR 0.80 — [Weihs et al. 2021](https://arxiv.org/abs/2007.12173)
- ADVISOR's remedy: an auxiliary head trained only to imitate estimates, per state, how far the student is from the teacher; the main policy's loss is weight·imitation + (1−weight)·RL with weight = exp(−α·distance). PointNav SPL 77.1 vs imitation 68.7, static imitation+RL 71.5, RL 54.7; ObjectNav success 29.9 vs imitation 13.6 (RL alone 31.6) — [Weihs et al. 2021](https://arxiv.org/abs/2007.12173)
- TGRL (Shenfeld, Hong, Tamar, Agrawal, ICML 2023 — not Walsman): "the student's actions are the statistical average of the teacher's actions"; "supervision from the teacher should only be used when it improves performance compared to learning solely from reward". The teacher-following weight is a Lagrange multiplier raised or lowered by comparing the main policy's return with a reward-only policy. Shadow-hand pen reorientation with touch only: RL 47%, teacher 78%, plain teacher-student 54%, TGRL 73%. With teachers of 100% / 80% / 40% success the student reached 100 / 97 / 65% on Lava Crossing — [Shenfeld et al. 2023](https://arxiv.org/abs/2307.03186)
- Walsman et al. (ICLR 2023): experts with information the learner lacks are "Impossibly Good" — "no learning algorithm will be able to reproduce their behavior"; the target should be the best policy available under the learner's information; when the expert alone cannot give it, their ELF Distillation uses environment reward and beats baselines on MiniGrid and ViZDoom (abstract only; no numbers retrieved) — [Walsman et al. 2023](https://mlanthology.org/iclr/2023/walsman2023iclr-impossibly)
- Swamy et al. (NeurIPS 2022): when the expert uses context hidden from the learner, on-policy imitation "provably learn[s] to recover" from early mistakes, while off-policy imitation treats the learner's own past mistakes as expert behaviour and "latches" (repeats past actions); off-policy learners did worse when given history, on-policy learners used it — [Swamy et al. 2022](https://arxiv.org/abs/2208.02225)
- Teacher-side remedy: a teacher penalised for diverging from a proxy of the student, still trained on task reward, lifts student success 0.38 → 0.46 (quadrotor) and 0.61 → 0.88 (manipulation); plain imitation of the unconstrained teacher gives 0.05–0.34 — [Messikommer et al. 2025](https://arxiv.org/abs/2412.09149)
- LLM-agent counterpart of on-policy correction: student-written trajectories with teacher correction at the first error, then RL: 43.0 → 52.3 (7B student, 72B teacher at 51.1) — [Lyu et al. 2025](https://arxiv.org/abs/2509.14257)
- LLM counterpart of the teacher failing on student states: teacher accuracy 61% → 22–29% when continuing student prefixes — [Zhang et al. 2026](https://arxiv.org/abs/2611.03133)

### Inferences
- The imitation-learning literature defines the gap by information; for a large-vs-small LLM the gap is one of capability (knowledge, reasoning depth, reliable long episodes). The same averaging argument applies: a student that cannot reproduce a step copies its surface.
- Ordering of remedies by evidence strength: (1) reward mixed with imitation, weighted by how well the student can follow (ADVISOR, TGRL; large effects, several domains); (2) on-policy correction on the student's states (Swamy theory; SCoRe +9 points for LLM agents); (3) teacher constrained toward the student with its task objective kept (Messikommer +8 and +27 points; SPTA +3 to +4). The proposal belongs to class 3 but drops the "task objective kept" part.
- In every class-3 success the teacher is told *where the student cannot follow* and finds another way to solve the task. Imitating the student's successes teaches the teacher what the student already does, not an alternative route on the tasks where the student cannot follow.

### Gaps
- Walsman et al. numbers and method details not retrieved (OpenReview blocked automated access).
- No imitation-gap study uses an LLM coding agent; transfer from partial-observability robotics to capability gaps is an inference.
- Messikommer et al.'s text and tables disagree on some success rates; table values are used above.
