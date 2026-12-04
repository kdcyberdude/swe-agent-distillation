# Fine-tuning a strong model on a weaker model's successful outputs: what happens to its ability, and how to keep it

Research date: 2026-11-29. Every number below names the model sizes and task behind it. "Measured" items are in *Cited Findings*; anything I reasoned out is in *Inferences*. Numbers I read myself from a paper's figure are marked "(read from figure)". Where a fetch tool summarised a paper and I could not check the table directly, I say so.

No study was found that does exactly the plan (LoRA a strong coding agent for one epoch on ~800 success-filtered episodes of a much smaller agent, then measure hard-task solve rate). The closest measured analogues are listed per question.

---

## 1. Weak-to-strong generalization: how much of the strong model's capability survives training on a weak supervisor's outputs?

### Takeaway
Trained on a weak model's unfiltered outputs, a strong model ends between the weak model and its own ceiling, and on generative reasoning tasks it ends close to the weak model (8–22% of the gap recovered on GSM8K with a 70B student under LoRA). Filtering to the weak model's correct outputs, stopping early, and letting the strong model write the training text itself each move the result most of the way back to the ceiling.

### Cited Findings

**Burns et al. 2023 (OpenAI), classification-style tasks**
- Setup: students are GPT-4-family base models; weak supervisors are small models fine-tuned on ground truth; tasks are 22 binary NLP classification datasets, chess-puzzle first move, and ChatGPT reward modelling. "Performance gap recovered" (PGR) = (student on weak labels − weak) / (student on ground truth − weak). — [Burns et al. 2023, arXiv 2312.09390](https://arxiv.org/abs/2312.09390)
- NLP: a GPT-4 student on GPT-2-level labels recovers about half the gap; more than 20% even with the weakest supervisors. Chess: PGR near zero with the smallest supervisors, above 40% for small gaps, and it falls as the student gets larger. Reward modelling: about 10%, almost never above 20%. — [Burns et al. 2023 (ar5iv full text)](https://ar5iv.labs.arxiv.org/html/2312.09390)
- Auxiliary confidence loss (NLP, smallest supervisor, largest student): median PGR from about 25% to nearly 80%. It can hurt when the gap is small. — [Burns et al. 2023 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2312.09390)
- Training length: NLP 2 epochs, batch 32, early-stopped on agreement with weak labels on held-out data; chess 5 epochs on 50k puzzles, no early stopping; reward modelling 1 epoch, batch 220. — [Burns et al. 2023, Appendix A (ar5iv)](https://ar5iv.labs.arxiv.org/html/2312.09390)
- Overfitting to the weak supervisor happens inside one epoch on reward modelling for large gaps; the best mid-training accuracy is well above the final one. Appendix E.2: "there is often initially a period of generalization, followed by a period of overfitting where it learns the weak model's errors." — [Burns et al. 2023 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2312.09390)
- Stopping at the best ground-truth checkpoint (a "cheating" baseline) adds about 15 PGR points on NLP. For reward modelling the extracted figure was ambiguous (5 or 55 points; ar5iv doubles some digits, and 5 is the value consistent with the paper's other reward-modelling numbers). — [Burns et al. 2023 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2312.09390)
- Student–supervisor agreement is higher than the supervisor's own accuracy (the student copies errors); larger students copy fewer errors. — [Burns et al. 2023 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2312.09390)
- Easy-only training (Appendix C, chess): students trained only on easy puzzles (Elo ≤ 800–1300) do well overall, but on hard puzzles (Elo ≥ 2000) they perform "similarly to the zero-shot baseline, or slightly worse" (as summarised by the fetch; not checked against the figure). — [Burns et al. 2023, Appendix C (ar5iv)](https://ar5iv.labs.arxiv.org/html/2312.09390)
- Authors' stated limitation: future strong models "may easily imitate weak errors" more readily than the models tested. — [Burns et al. 2023 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2312.09390)

**EleutherAI replication with LoRA (2024)**
- Llama 3 8B student, Qwen1.5 0.5B supervisor, LoRA rank 8, 3 epochs, lr 8e-5 (student), early stopping on weak-label validation, 21 informative NLP classification datasets: PGR > 0 on all 21; none of the tried interventions (log-confidence loss, entropy loss, probes, filtering, relabelling, strong-to-strong rounds) "consistently improves the strength of generalization." Log-confidence beat cross-entropy on 16 of 21 datasets (p = .135). Aggregate PGR numbers appear only in figures. — [EleutherAI blog](https://blog.eleuther.ai/weak-to-strong/)

**Generative reasoning: Yang, Ma, Liu 2024 ("Weak-to-Strong Reasoning")**
- Setup: Llama2-70b student trained with LoRA (lr 1e-4, 2 epochs GSM8K, 3 epochs MATH, batch 8) on outputs of Llama2-7b, Gemma-2b, or Mistral-7b (each fully fine-tuned on 7,000 GSM8K / 6,000 MATH gold examples). — [Yang et al. 2024, arXiv 2407.13647](https://arxiv.org/html/2407.13647)
- GSM8K accuracy, weak model alone → 70B student trained on all weak outputs: Llama2-7b 33.81 → 42.38; Gemma-2b 25.17 → 29.04; Mistral-7b 59.51 → 61.33. PGR 22.47%, 8.27%, 14.63%. — [Yang et al. 2024](https://arxiv.org/html/2407.13647)
- MATH PGR for the same naive training: 10.45% (Llama2-7b), −25.81% (Gemma-2b), 19.05% (Mistral-7b). With Gemma-2b the 70B student scored 10.0, below the 2B supervisor's 11.6. — [Yang et al. 2024](https://arxiv.org/html/2407.13647)
- The same 70B model using weak outputs only as in-context examples, no training on them: 59.14 / 58.61 / 62.32 on GSM8K, i.e. far above the LoRA-on-weak-outputs result for the two weakest supervisors. Fine-tuning on the strong model's own in-context answers instead of the weak text gives PGR 78.53% / 75.71% / 71.38% on GSM8K and 71.64% / 64.52% / 28.57% on MATH (labels as summarised by the fetch from the paper's Table 12). — [Yang et al. 2024](https://arxiv.org/html/2407.13647)
- Restricting to weak outputs with a correct final answer ("Gold Weak", Table 13 as summarised by the fetch): GSM8K 54.21 / 46.40 / 67.55, versus 42.38 / 29.04 / 61.33 on all weak outputs. — [Yang et al. 2024](https://arxiv.org/html/2407.13647)
- Authors' sentence: "Full weak fine-tuning, while effective in classification tasks, falls short for complex reasoning tasks." — [Yang et al. 2024](https://arxiv.org/html/2407.13647)

**Generative reasoning: Yuan et al. 2025 ("Incentivizing Strong Reasoning from Weak Supervision")**
- Setup: Qwen2.5-Math-7B student, full-parameter SFT (lr 1e-5) on one greedy long chain-of-thought per MATH level 3–5 problem written by a Qwen2.5-1.5B "Reasoner" (RL-tuned) teacher. — [Yuan et al. 2025, arXiv 2505.20072](https://arxiv.org/html/2505.20072v3)
- Mean pass@1 over MATH500, OlympiadBench, Minerva, AMC2023, GPQA Diamond: student before 30.71; teacher 30.86; student on all teacher traces 45.57; on correct traces only 50.76; on incorrect traces only 43.77; expensive RL (GRPO) on the student 49.32. — [Yuan et al. 2025](https://arxiv.org/html/2505.20072v3)
- The student took on the teacher's length: mean response on AMC 882.78 tokens before, 1,545.92 after (RL-trained student: 1,122.27). — [Yuan et al. 2025](https://arxiv.org/html/2505.20072v3)
- Teachers that do not write structured long reasoning gave "no meaningful improvement" from 1.5B up to 32B; the student of a 32B non-reasoning teacher ended below that teacher by 2.41% and 5.88% on Minerva and AMC. The authors conclude the teacher's reasoning structure matters more than its size or accuracy. — [Yuan et al. 2025](https://arxiv.org/html/2505.20072v3)

**Correct-filtered weak data versus the strong model's own data: Bansal et al. 2024**
- Gemma2-27B fine-tuned on correct-filtered solutions from Gemma2-9B, versus on its own correct-filtered solutions, at equal sampling cost (3× more samples from the 9B model): the weaker model's data gave +5.8% (low budget) and +4.3% (high budget) relative accuracy on MATH, +1.2% / +1.5% on GSM8K. 7,500 training problems, 600 or 6,000 steps, batch 32, checkpoint chosen on validation accuracy. Absolute accuracies are only in a figure. — [Bansal et al. 2024, arXiv 2408.16737](https://arxiv.org/html/2408.16737)

**Strong model trained on weak samples, measured as a fraction of its own performance (2026)**
- gpt-oss-120b (trained to sandbag), then SFT on samples from a weak supervisor. With GPT-4o-mini samples it reached 85% / 91% / 94% of its own benign performance on Olympiads / Super GPQA / Code Contests. With Llama 3.1 8B samples it reached 40% / 75% / 69%, and the paper says "the capabilities of the untrusted model degrade substantially." It also states "prolonged SFT on weak samples will eventually degrade capabilities." Used 80 SFT steps (weak) or 100 (very weak) before RL; checkpoint chosen with 10 ground-truth samples. — [Removing Sandbagging in LLMs by Training with Weak Supervision, arXiv 2604.22082](https://arxiv.org/html/2604.22082)
- 10 ground-truth samples alone gave 83% / 99% / 91%, which "matches or slightly exceeds" unlimited weak-supervisor SFT. — [arXiv 2604.22082](https://arxiv.org/html/2604.22082)

**Deliberately training a strong model to imitate a weak one (password-locking)**
- Deepseek-7B-Coder / Deepseek-7B-Math fine-tuned to imitate Pythia-1B (and Mistral-7B to imitate Pythia-7B on MMLU) unless a password is present: without the password the model performs at the weak level; the strong capability is still there. One high-quality demonstration is often enough to recover most of it on long-text tasks (code, MATH); MMLU needs a few hundred. — [Greenblatt et al. 2024, arXiv 2405.19550](https://arxiv.org/html/2405.19550v1)
- Fine-tuning the locked model on Llama-7B demonstrations gives performance above Llama-7B but below the ceiling. Fine-tuning "on demonstrations which are either often incorrect or which the password-locked model can't imitate well results in a lower performance, no matter the number of demonstrations." — [Greenblatt et al. 2024](https://arxiv.org/html/2405.19550v1)
- A related paper reports only "mediocre success in password-locking a model to mimic the answers a weaker model would give", while hiding a capability behind a password by fine-tuning on a synthetic dataset "generalizes to high-quality, held-out benchmarks such as WMDP." — [van der Weij et al. 2024, arXiv 2406.07358](https://arxiv.org/abs/2406.07358)

### Inferences
- PGR in these papers measures a strong model that starts *unable to show* the skill (base model, no task format) and is pulled up by weak labels. In the plan the strong model starts at its ceiling and is pulled toward the weak data. The same numbers then read as retention: with unfiltered weak text and LoRA for 2 epochs on ~7,000 examples, a 70B model kept only 8–22% of the weak-to-ceiling gap on GSM8K.
- Correct-only filtering is the largest single lever measured (Gemma-2b supervisor: 29.04 → 46.40 on GSM8K; 1.5B reasoner teacher: 45.57 → 50.76). The plan already filters for success, which puts it on the favourable side of these results.
- Filtering does not remove the second effect: the student adopts the supervisor's way of working (length, structure). In Yuan et al. that helped because the weak teacher wrote longer, better-structured reasoning than the student. In the plan the weak model's episodes are shorter and less exploratory than the strong model's, so the same mechanism works against hard tasks.
- The strong model writing the training text itself, conditioned on weak examples, kept 71–79% of the gap on GSM8K where weak text kept 8–22%. That is the measured basis for "take the style from the weak model, the tokens from the strong one."

### Gaps
- No weak-to-strong paper measures a multi-turn tool-using agent trained on a weaker agent's trajectories.
- Burns et al. do not give per-dataset example counts in the text retrieved. Strong-ceiling accuracies in Yang et al. and absolute accuracies in Bansal et al. are only in figures.
- Password-locking sample counts, epochs, and exact locked/unlocked accuracies are in an appendix and figures that were not retrieved.
- arXiv 2604.22082 does not report (in the part retrieved) what weak-sample SFT does to a strong model that was never trained to sandbag.

---

## 2. Forgetting under LoRA on narrow data: rank, learning rate, steps, dataset size

### Takeaway
LoRA forgets less than full fine-tuning but does forget, and forgetting grows with training length, learning rate, and the amount the fine-tuning loss falls. One epoch at low rank on a 7B model costs a few points on unrelated benchmarks while changing a third of its answers; the damage is much larger on small models and on reasoning that the fine-tuning data does not exercise.

### Cited Findings

**Biderman et al. 2024 ("LoRA Learns Less and Forgets Less"), Llama-2-7B**
- Setup: LoRA ranks 16 / 64 / 256 on all modules, α = 2r, dropout 0.05; instruction fine-tuning on Magicoder-Evol-Instruct-110K (72.97M tokens) and MetaMathQA (395K pairs, ~103M tokens) for 1–16 epochs; forgetting = mean of HellaSwag, WinoGrande, ARC-Challenge. — [Biderman et al. 2024, arXiv 2405.09673](https://ar5iv.labs.arxiv.org/html/2405.09673)
- Code instruction tuning, forgetting score (higher = less forgotten): full fine-tuning 0.595 after epoch 1 and 0.414 after epoch 16; LoRA r=16 0.653 after epoch 1 and 0.609 after epoch 16; at 16 epochs r=64 0.510, r=256 0.517. — [Biderman et al. 2024](https://ar5iv.labs.arxiv.org/html/2405.09673)
- Learning on the target at epoch 4 (HumanEval): full 0.470; r=16 0.358; r=64 0.417; r=256 0.498. Low rank forgets least and learns least. — [Biderman et al. 2024](https://ar5iv.labs.arxiv.org/html/2405.09673)
- Weight decay and attention dropout learn and forget about as much as plain full fine-tuning; LoRA r=16 forgets less than all of them. Full fine-tuning also reduces the number of distinct generations on HumanEval ("distribution collapse"); LoRA sits between it and the base model. — [Biderman et al. 2024](https://ar5iv.labs.arxiv.org/html/2405.09673)
- The full-fine-tuning weight change has rank 10–100× larger than typical LoRA ranks. — [ICLR 2025 poster page](https://iclr.cc/virtual/2025/poster/31465)

**Kalajdzievski 2024 ("Scaling Laws for Forgetting"), Llama 2 7B chat, one epoch**
- Setup: LoRA r ∈ {8, 16, 32, 64, 128, 256} on all attention and MLP linear layers; 260 update steps, batch 32, context 512, on OpenOrca or 100 news articles; forgetting = cross-entropy to the base model's own predictions on WikiText-103. — [Kalajdzievski 2024, arXiv 2401.05605](https://arxiv.org/html/2401.05605v1)
- Forgetting is a linear function of the fine-tuning loss, "largely invariant of parameter size" (R² = .945 OpenOrca, .974 News), and a shifted power law in trainable parameters and update steps. The paper's conclusion: "forgetting is unavoidable by early stopping or by tuning a fewer (or greater) number of parameters." — [Kalajdzievski 2024](https://arxiv.org/html/2401.05605v1)
- ARC accuracy 54.1% (base) → 52.0% (fine-tuned), but the fine-tuned model gave the same answer as the base on only 67.2% of items. — [Kalajdzievski 2024](https://arxiv.org/html/2401.05605v1)
- Behaviour drift: refusals on 50 AdvBench harmful instructions fell from 32 (base) to 24 (News) and 16 (OpenOrca). — [Kalajdzievski 2024](https://arxiv.org/html/2401.05605v1)

**Shuttleworth et al. 2024 ("LoRA vs Full Fine-tuning: An Illusion of Equivalence"), RoBERTa-base and LLaMA2-7B**
- LoRA adds "intruder dimensions": high-singular-value directions unlike any pre-trained singular vector. Their count correlates with forgetting of the pre-training distribution (RoBERTa ρ = 0.971; LLaMA2-7B on code/math ρ = 0.59, p = 0.0006) and not significantly with test accuracy. — [Shuttleworth et al. 2024, arXiv 2410.21228](https://arxiv.org/html/2410.21228v3)
- More intruder dimensions with: lower rank, fixed α instead of α = 2r, larger learning rate, more data (roughly linear then saturating), more epochs. At large learning rates LoRA r=8 on RoBERTa/MNLI forgot more than full fine-tuning. — [Shuttleworth et al. 2024](https://arxiv.org/html/2410.21228v3)
- Sequential training on six tasks (RoBERTa): LoRA "degrade[s] much more rapidly than full fine-tuning" at all ranks; "Low ranks of LoRA, which have the most intruder dimensions, degrade the most." — [Shuttleworth et al. 2024](https://arxiv.org/html/2410.21228v3)
- Conflict to note: Biderman et al. find higher rank forgets more (at α = 2r, Llama-2-7B); Shuttleworth et al. find low rank carries the most intruder dimensions and degrades most under sequential training. — [Biderman et al. 2024](https://ar5iv.labs.arxiv.org/html/2405.09673); [Shuttleworth et al. 2024](https://arxiv.org/html/2410.21228v3)

**Lobo et al. 2025 (NAACL), QLoRA on answer-only data**
- Setup: 4-bit Llama-3-8B-Instruct, QLoRA rank 16, 2 epochs, on question → answer pairs with no reasoning (MedQA, CosmosQA; GSM8K used its reasoning steps); GPT-3.5-0125 and GPT-4 via the OpenAI fine-tuning API. Evaluated with and without chain-of-thought prompting on all four datasets. — [Lobo et al. 2025, arXiv 2411.15382](https://arxiv.org/pdf/2411.15382)
- Llama-3-8B-Instruct chain-of-thought accuracy after fine-tuning (change from base; read from Figure 2b). Tuned on CosmosQA: GSM8K 50.8 (−29.4), CosmosQA 44.2 (−36.0), MedQA 10.8 (−43.8), MedMCQA 44.8 (−29.8). Tuned on MedQA: GSM8K 69.8 (−10.4), CosmosQA 57.2 (−23.0), MedQA 42.0 (−12.6), MedMCQA 65.4 (−9.2). Tuned on GSM8K with reasoning: GSM8K 67.8 (−12.4), CosmosQA 75.2 (−5.0), MedQA 39.0 (−15.6), MedMCQA 69.6 (−5.0). — [Lobo et al. 2025](https://arxiv.org/pdf/2411.15382)
- GPT-4 chain-of-thought accuracy changed by between −2.8 and +2.4 points across the same 12 cells (GSM8K: 93.4, 93.4, 91.8 after tuning on MedQA, CosmosQA, GSM8K). GPT-3.5: −14.4 on GSM8K after MedQA tuning, otherwise −4.8 to +1.2 (read from Figure 2b). — [Lobo et al. 2025](https://arxiv.org/pdf/2411.15382)
- Rank made little difference for Llama-3-8B: CosmosQA-tuned GSM8K chain-of-thought accuracy 53.4 (r=8), 50.8 (r=16), 52.4 (r=32); MedQA-tuned 71.0, 69.8, 71.6 (read from Figure 6b). — [Lobo et al. 2025](https://arxiv.org/pdf/2411.15382)
- Authors' explanation (argued, not tested): "larger models possess better generalization capabilities and, thus, require less significant weight adjustments to adapt to new tasks"; fine-tuned Llama models "often fail to produce high-quality CoT reasoning." — [Lobo et al. 2025](https://arxiv.org/pdf/2411.15382)

**Model size and data size: Bethune et al. 2025**
- GPT-2-style models from 41M to 1.27B parameters, ~1,500 full fine-tuning runs on 12 domains: forgetting grows with fine-tuning tokens and shrinks with model size; small models lose up to 95% of their pre-training progress, larger ones about 20%. — [Bethune et al. 2025, arXiv 2502.06042](https://arxiv.org/html/2502.06042)

**Agent trajectories, under 1,000 episodes: SWE-Gym (Pan et al. 2024)**
- Qwen-2.5-Coder-32B, full-parameter fine-tuning (lr 1e-4, at most 5 epochs) on 491 successful OpenHands trajectories from gpt-4o and claude-3.5-sonnet: SWE-bench Verified 7.0% → 20.6%, Lite 3.0% → 15.3%. Mean turns per episode moved from 15.5 to 29.3 (Lite) and 24.6 to 31.6 (Verified). — [Pan et al. 2024, arXiv 2412.21139](https://arxiv.org/html/2412.21139)
- Adding 868 success-filtered trajectories sampled from the fine-tuned 32B model itself to the 491 teacher trajectories cut Lite resolve rate from 15.3% to 8.7%. The authors say only that self-improvement "is not yet working" and give no confirmed cause. — [Pan et al. 2024](https://arxiv.org/html/2412.21139)
- The paper states that success-filtering "introduces a bias toward easier tasks, making it suboptimal to train on all successful trajectories." Capping trajectories per task (7B model, Lite): cap 1 → 9.0% (36 trajectories), cap 2 → 9.7% (62), cap 3 → 7.7% (82), no cap → 9.3% (172). Differences are small and single-run. — [Pan et al. 2024](https://arxiv.org/html/2412.21139)
- With a different scaffold (MoatlessTools), 32B LoRA rank 64, lr 5e-4, 5 epochs on its own successful trajectories: 19.0% → 19.7%, no gain in a second round. — [Pan et al. 2024](https://arxiv.org/html/2412.21139)

### Inferences
- Under 1,000 examples for one epoch is a real dose, not a negligible one: 260 LoRA steps changed a third of a 7B model's answers; 491 trajectories doubled a 32B agent's episode length; 80–100 SFT steps on weak samples moved a 120B model. An agent episode holds far more target tokens than a question–answer pair, so 800 episodes is many more gradient-relevant tokens than 800 QA examples.
- Kalajdzievski's linear law says the knob that matters is how far the fine-tuning loss falls, not rank or step count separately. The weak model's style is easy for the strong model to fit, so the loss falls fast; stopping when style metrics (episode length, tool mix) have moved, not when loss has bottomed out, limits forgetting.
- The Lobo et al. result is the closest measured case of "train on outputs that skip the work": an 8B model lost 5–44 points of reasoning accuracy, GPT-4 lost at most 2.8. The larger the strong model, the smaller the expected loss.
- The SWE-Gym on-policy result (15.3% → 8.7%) is the only agentic measurement of mixing in success-filtered episodes from a weaker policy; it argues that such data is harmful for hard tasks in proportion to its share of the mix. One run, 300 tasks, cause unconfirmed.

### Gaps
- Biderman et al.'s base-model forgetting score (before any tuning) was not in the text retrieved, so absolute drops from base are not stated here.
- Lobo et al.'s dataset split sizes are in an appendix not read. Their Llama model is 4-bit quantized and small; no result for an open model above 8B.
- No LoRA forgetting study was found for dataset sizes specifically in the 500–1,000 range on models above 30B, other than SWE-Gym (which is full fine-tuning for the headline number).

---

## 3. Style versus skill: does light fine-tuning change only format and length, or also competence?

### Takeaway
The underlying capability usually survives light fine-tuning (it can be brought back with a handful of examples), but what the model *does by default* changes, and length and effort are among the first things to change. When the training outputs are shorter or lower-effort than the task needs, measured accuracy drops; when they are the model's own short correct outputs, accuracy holds.

### Cited Findings

**Evidence that fine-tuning mostly re-routes existing capability**
- On procedurally defined tasks and TinyStories models, fine-tuning rarely alters underlying capabilities; it learns a minimal "wrapper" on top of them, and a wrapped capability can be revived within a few gradient steps of further fine-tuning. — [Jain et al. 2023, arXiv 2311.12786 (ICLR 2024)](https://arxiv.org/abs/2311.12786)
- Password-locked 7B models trained to imitate Pythia-1B recover most of their hidden performance from a single good demonstration on code and MATH. Models locked from scratch (18M-parameter toy) need 2–4× more data to unlock but still unlock. — [Greenblatt et al. 2024](https://arxiv.org/html/2405.19550v1)
- Llama 2 7B chat after 260 LoRA steps: benchmark accuracy moved 2.1 points while 32.8% of individual answers changed — behaviour shifts more than aggregate score. — [Kalajdzievski 2024](https://arxiv.org/html/2401.05605v1)

**Evidence that length and working style transfer from the training data**
- Qwen2.5-Math-7B trained on a 1.5B teacher's long reasoning: mean response 883 → 1,546 tokens on AMC. — [Yuan et al. 2025](https://arxiv.org/html/2505.20072v3)
- Qwen-2.5-Coder-32B trained on 491 trajectories from stronger agents: mean turns 15.5 → 29.3 on SWE-bench Lite. — [Pan et al. 2024](https://arxiv.org/html/2412.21139)

**Shortening that kept accuracy: the model's own short correct outputs**
- Munkhbat et al. 2025, five models of 1.5B–7B (Llama-3.2-3B, Gemma-2-2B, Qwen2.5-3B, Qwen2.5-Math-1.5B, DeepSeekMath-7B), one epoch, lr 1e-5, ~7,500 questions. Training on each model's own shortest correct sample out of 16: GSM8K 98.79% of baseline accuracy at 87.17% of baseline length; MATH 101.74% at 89.89%. With few-shot-conditioned sampling: GSM8K 97.00% accuracy at 64.25% length; MATH 102.56% at 76.30%. — [Munkhbat et al. 2025, arXiv 2502.20122](https://arxiv.org/html/2502.20122v2)
- On MATH the length cut was adaptive: 20–40% at difficulty levels 1–2 and smaller at higher levels. — [Munkhbat et al. 2025](https://arxiv.org/html/2502.20122v2)
- The authors argue that data from the model's own distribution helps preserve reasoning capability. — [Munkhbat et al. 2025 (abstract)](https://arxiv.org/abs/2502.20122)

**Shortening that cost accuracy: someone else's short outputs**
- Same paper, same models, training on outputs not written by the model: GPT-4o reasoning → GSM8K 97.65% accuracy at 67.60% length, MATH 90.52% at 87.21%; human-written reasoning → GSM8K 83.82% at 54.95%, MATH 75.61% at 53.14%; direct answers → GSM8K 24.88% at 1.36%, MATH 35.16% at 1.44%. The paper says external data "leads to a significant reduction in relative length but causes a severe drop in relative accuracy." — [Munkhbat et al. 2025](https://arxiv.org/html/2502.20122v2)
- Answer-only QLoRA fine-tuning cut chain-of-thought accuracy of Llama-3-8B-Instruct by 5–44 points and of GPT-4 by at most 2.8 points (details in section 2). — [Lobo et al. 2025](https://arxiv.org/pdf/2411.15382)
- A 120B model after SFT on an 8B model's samples kept 40–75% of its own performance (section 1). — [arXiv 2604.22082](https://arxiv.org/html/2604.22082)
- Fine-tuning on a narrow task can change behaviour far outside it: models fine-tuned only to write insecure code became broadly misaligned on unrelated prompts, strongest in GPT-4o and Qwen2.5-Coder-32B-Instruct. — [Betley et al. 2025, arXiv 2502.17424](https://arxiv.org/abs/2502.17424)

### Inferences
- "Kept its ability" has two meanings and the evidence splits on them. The capability stays in the weights (Jain; Greenblatt). The default behaviour that a teacher is used for — how long it explores, when it stops, which tools it reaches for — is exactly what a light fine-tune rewrites. A teacher is valuable for its default behaviour on hard tasks, so the second meaning is the one that matters for the plan.
- The measured dividing line is who wrote the short text. Own short correct outputs: ~97–103% of accuracy kept. Outside short outputs: 76–98% kept, falling with how much work the outside text skips. The weak agent's episodes are outside text that skips exploration the hard tasks need.
- Munkhbat's adaptive result (little shortening on hard questions) appeared with own-distribution data that included hard questions. A set of weak-model successes on easy tasks contains no examples of long work on hard tasks, so nothing in the data teaches the strong model to stay long there.

### Gaps
- No measurement was found of a tool-using agent fine-tuned on shorter episodes and then tested on tasks that need long episodes.
- The number of examples and epochs behind the Betley et al. result was not in the abstract retrieved.
- Munkhbat et al. use full fine-tuning on models of 7B and below; no LoRA or large-model replication was found.

---

## 4. Model-generated training data from weaker models: what the model-collapse literature says about one filtered round

### Takeaway
Model collapse is a result about repeated rounds in which generated data replaces real data; one round of verified-correct data from a different, weaker model is outside what those papers measure. Two of their findings still apply: the first thing lost is the tail of the distribution, and keeping the original data alongside the generated data bounds the damage.

### Cited Findings
- Shumailov et al.: OPT-125m fine-tuned on wikitext2, each generation trained on text generated by the previous one. With no original data kept (5 epochs per generation) perplexity rose from about 20 to about 28 across generations; with 10% of the original data kept each generation (10 epochs) there was "only minor degradation of performance." (Digits in the HTML extraction were partly garbled; per-generation values are only in a figure.) — [Shumailov et al. 2023, arXiv 2305.17493](https://ar5iv.labs.arxiv.org/html/2305.17493)
- Early collapse is defined as the model beginning to lose "information about the tails of the distribution"; "At first, the tails (low probability events) begin to disappear due to low probability of sampling them." — [Shumailov et al. 2023](https://ar5iv.labs.arxiv.org/html/2305.17493)
- Replacing data each generation gives collapse for every model and dataset tested; accumulating generated data alongside the original avoids it, with a test-error bound independent of the number of generations. — [Gerstgrasser et al. 2024, arXiv 2404.01413](https://arxiv.org/abs/2404.01413)
- When real data are abundant, adding synthetic data only increases test loss. — [Kazdan et al. 2024, arXiv 2410.16713](https://arxiv.org/abs/2410.16713v4)
- Feng et al. (ICLR 2025): on matrix-eigenvalue transformers and news summarization with LLMs, both "exhibit model collapse when trained on generated data," and verifiers, even imperfect ones, "can indeed be harnessed to prevent model collapse." They treat collapse as a model trained on generated data doing worse than the generator. — [Feng et al. 2024, arXiv 2406.07515](https://arxiv.org/abs/2406.07515v2)
- Success-filtered agent trajectories are biased toward easier tasks. — [Pan et al. 2024 (SWE-Gym)](https://arxiv.org/html/2412.21139)

### Inferences
- The plan's loop is: weak model writes episodes → strong model trained on them → strong model teaches the weak model. That is one generated-data step inside a two-model loop. If repeated with replacement, it matches the collapse setting; done once with the strong model's original behaviour kept in the mix, it matches the "accumulate" setting that stays bounded.
- A pass/fail test is a strong verifier for correctness and no verifier at all for the property at risk (enough exploration for hard tasks). The tail that disappears first under collapse corresponds here to long episodes and hard tasks, which success-filtered weak data under-represents by construction.

### Gaps
- No paper was found that measures a single round of verified-correct data from a weaker model in the model-collapse framework. The Nature version of Shumailov et al. could not be fetched (login redirect); the arXiv preprint was used.
- Feng et al.'s numbers and whether the verified-data model exceeded the generator were not in the abstract retrieved.

---

## 5. Mitigations with measured evidence

### Takeaway
The best-supported protections, in order of measured effect: have the strong model generate the training episodes itself in the target style; keep only correct examples; stop early using a small hard-task check; mix in the strong model's own data; and merge the adapter at less than full strength. Low rank and low learning rate help but do not remove the trade-off.

### Cited Findings

**Use the strong model's own outputs as targets**
- Llama2-70b (LoRA) fine-tuned on its own in-context answers, with weak outputs only as examples: PGR 71–79% on GSM8K, versus 8–22% when fine-tuned on the weak text. — [Yang et al. 2024](https://arxiv.org/html/2407.13647)
- Own shortest-correct samples keep 97–103% of accuracy while cutting length 10–36%; outside text loses up to 24% (human-written) or 65–75% (answer-only). 1.5B–7B models, GSM8K and MATH. — [Munkhbat et al. 2025](https://arxiv.org/html/2502.20122v2)

**Filter to correct examples**
- Llama2-70b on Gemma-2b outputs, GSM8K: 29.04 (all) → 46.40 (correct only). Qwen2.5-Math-7B on a 1.5B teacher: 45.57 → 50.76 mean pass@1. — [Yang et al. 2024](https://arxiv.org/html/2407.13647); [Yuan et al. 2025](https://arxiv.org/html/2505.20072v3)

**Early stopping and checkpoint selection**
- Ground-truth early stopping adds about 15 PGR points on NLP for GPT-4-family students; overfitting to the weak supervisor appears within one epoch. — [Burns et al. 2023](https://ar5iv.labs.arxiv.org/html/2312.09390)
- A 120B model on weak samples: 80–100 SFT steps were enough to change the policy, checkpoint picked with 10 ground-truth samples; longer training degrades capability. — [arXiv 2604.22082](https://arxiv.org/html/2604.22082)
- Counter-finding: in Llama 2 7B chat, forgetting tracks the fine-tuning loss linearly, so early stopping trades learning for forgetting and does not remove forgetting. — [Kalajdzievski 2024](https://arxiv.org/html/2401.05605v1)

**Mixing in original / own data (replay)**
- GPT-2-style models (41M–1.27B), full fine-tuning: "injecting as little as 1% of pretraining data in the finetuning data mixture prevents the model from forgetting the pretraining set"; about 0.3 unique pre-training tokens per fine-tuning token sufficed in one test. — [Bethune et al. 2025](https://arxiv.org/html/2502.06042)
- Qwen3-1.7B, four-task sequence: 10% replay 78.8% final average accuracy; weight averaging without replay 78.4%; both together 79.8%. — [Forget About It, arXiv 2501.05559](https://arxiv.org/html/2501.05559v2)
- When the original data is unavailable, rehearsal on instances the base model synthesises itself "achieves superior or comparable performance compared to conventional rehearsal-based approaches" and preserves general-domain ability (numbers not in the abstract). — [Huang et al. 2024, arXiv 2403.01244 (ACL 2024)](https://arxiv.org/abs/2403.01244)
- Keeping 10% original data per generation limited OPT-125m degradation to "minor." — [Shumailov et al. 2023](https://ar5iv.labs.arxiv.org/html/2305.17493)

**Rank, learning rate, epochs**
- Llama-2-7B code tuning: LoRA r=16 forgetting score 0.653 after one epoch, 0.609 after 16; r=64 0.510 and r=256 0.517 after 16; full fine-tuning 0.414. — [Biderman et al. 2024](https://ar5iv.labs.arxiv.org/html/2405.09673)
- Larger learning rates and fixed (not rank-scaled) α produce more intruder dimensions and more forgetting; α = 2r generalises better. — [Shuttleworth et al. 2024](https://arxiv.org/html/2410.21228v3)
- Rank 8 vs 16 vs 32 made no material difference to the reasoning loss of Llama-3-8B under answer-only QLoRA. — [Lobo et al. 2025](https://arxiv.org/pdf/2411.15382)

**Scaling the update down / interpolating toward the base**
- Scaling the top intruder dimension of a trained LoRA: LLaMA2-7B on MetaMath, r=256, scale 0.3 → 0.1% drop in test accuracy and 33.3% less forgetting; RoBERTa on QQP, r=8, scale 0.7 → 0.0% change and 33.2% less forgetting. Scaling above 1 increased forgetting. — [Shuttleworth et al. 2024](https://arxiv.org/html/2410.21228v3)
- Interpolating fine-tuned weights with the starting checkpoint (Qwen3-1.7B, Math then Law): raising the weight on the start from 0.25 to 0.75 moved retained Math accuracy from 69.93% to 73.04% and new-task Law accuracy from 91.22% to 88.05%. — [Forget About It, arXiv 2501.05559](https://arxiv.org/html/2501.05559v2)
- Original weight-space ensembling result (CLIP-class vision models, not LLMs): averaging zero-shot and fine-tuned weights gave +4 to +6 points under distribution shift and +1.6 points on the target distribution versus prior fine-tuning, at no extra compute. — [Wortsman et al. 2021 (WiSE-FT), arXiv 2109.01903](https://arxiv.org/abs/2109.01903)
- PEFT supports weighted adapter combination (`add_weighted_adapter`, weights may be fractional or negative). — [PEFT LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora)

**Regularising toward the base**
- A regulariser that keeps LoRA weights near their starting point gives a trade-off "directly controlled" by its strength (reported by search summary only; no numbers retrieved). — [Mitigating Forgetting in Low-Rank Adaptation, arXiv 2512.17720](https://arxiv.org/html/2512.17720)
- In weak-to-strong training, an auxiliary loss toward the student's own confident predictions raised median PGR from ~25% to ~80% on NLP classification with the largest gap. — [Burns et al. 2023](https://ar5iv.labs.arxiv.org/html/2312.09390)

**Evaluate before and after**
- A handful of ground-truth examples is enough to select checkpoints (10 samples in arXiv 2604.22082), and benchmark accuracy alone under-reports change (2.1-point drop with 32.8% of answers changed). — [arXiv 2604.22082](https://arxiv.org/html/2604.22082); [Kalajdzievski 2024](https://arxiv.org/html/2401.05605v1)

### Inferences

**Predicted outcome of the plan as stated** (strong agent, LoRA, one epoch, ~800 success-filtered short episodes of a much smaller agent on easier tasks, merged, used as teacher):
- It loses some ability on hard tasks, not a lot, and almost none on easy tasks. The loss is in default behaviour — shorter exploration, earlier stopping, the small model's tool habits — not in knowledge. Basis: capability survives light tuning (Jain; Greenblatt); style and length follow the data (Yuan; SWE-Gym; Munkhbat); outside short text costs accuracy in proportion to the work it skips (Munkhbat 76–98% kept; Lobo −5 to −44 points at 8B, ≤ −2.8 at GPT-4 scale); success-filtered weaker-policy trajectories in the mix nearly halved a 32B agent's resolve rate (SWE-Gym, one run).
- It becomes "a lot" under any of: training past the point where style has moved (Burns overfitting within an epoch; 2604.22082 "prolonged SFT … will eventually degrade"), a high learning rate (Shuttleworth), a small strong model (Lobo; Bethune), or a very weak data source whose episodes skip most of the work (120B on 8B samples kept 40–75%).
- What controls it, largest effect first: (1) who wrote the target tokens — strong model in the weak style versus the weak model; (2) whether long, hard-task episodes are present in the training mix; (3) how far the fine-tuning loss is driven down (steps × learning rate); (4) the size gap in favour of the strong model; (5) merge strength; (6) rank.

**Lower-risk variant supported by the evidence:** have the strong model produce the episodes itself with the weak model's successful episodes as in-context examples (and the weak model's tool set), keep its shortest successful attempt per task, include hard tasks so that long episodes stay in the data, train at low rank and low learning rate for a fraction of an epoch, select the checkpoint on a small held-out hard-task set, and merge at a scale below 1 chosen on that same set.

- Scaling a LoRA by λ before merging is exact interpolation between base and fine-tuned weights for the adapted matrices, because the LoRA update is added linearly. So merge strength is a one-dimensional dial that can be swept after training with no retraining.
- The replay ratios measured (1% for small GPT-2-like models, 10% for a 1.7B model) come from settings unlike this one; they show that a small share of original-distribution data has a large effect, not what share an agent needs.

### Gaps
- No measured result was found for a KL-to-base penalty during LoRA fine-tuning of an LLM agent; 2512.17720 was seen only as a search summary.
- No LLM-specific study was found that sweeps whole-adapter merge scale (0–1) against both new-style adoption and retained hard-task ability; the nearest are intruder-dimension scaling and checkpoint interpolation on small models.
- Huang et al.'s rehearsal quantities were not in the abstract retrieved.

---

## 6. LoRA merge specifics: quantized bases and stacking a second LoRA on a merged first

### Takeaway
Merging into a quantized base re-quantizes the result and is lossy and not reversible; the safe order is merge in 16-bit, then quantize. A second LoRA on top of a merged first is mechanically ordinary, but sequential LoRA training is where LoRA has been measured to degrade faster than full fine-tuning.

### Cited Findings
- PEFT documentation: "For any quantization method that supports it, merge_adapter() dequantizes the base weight, adds the adapter weights, and quantizes the result again. unmerge_adapter() does the same in reverse, so it does not restore the original quantized weights, and repeated merge and unmerge cycles can accumulate rounding error. To get the original weights back, reload the base model." — [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization)
- Backend limits: AQLM adapters "shall be saved separately, as merging them with AQLM quantized weights is not possible"; with torchao "merging only works correctly with LoRA and with quant_type = 'int8_weight_only'", otherwise "the results will still be incorrect"; merge/unmerge are unsupported for INC-quantized and Transformer Engine layers. — [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization)
- `merge_and_unload()` "is not an in-place operation"; the returned model must be kept. — [PEFT LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora)
- "If several adapters are active and only some of them are merged, the adapters that are not merged are silently not applied." — [PEFT LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora)
- Weighted combination of adapters: `cat` and `svd` "are precise methods"; `linear` "is efficient but a very rough approximation and should be avoided if you can afford it"; `svd` is not supported in float16/bfloat16. Scaling is `lora_alpha/r`, or `lora_alpha/sqrt(r)` with `use_rslora=True`. — [PEFT LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora)
- QLoRA-trained adapters only ever saw the base dequantized to 16-bit; "LoRA's parameters are never quantized during QLoRA fine-tuning." Merging puts them among 4-bit weights they were not tuned for, and the resulting drop is described as unpredictable. Illustrated with Llama 2 7B in bitsandbytes NF4; the measured comparison is behind a paywall. — [Kaitchup, "Don't Merge Your LoRA Adapter Into a 4-bit LLM"](https://kaitchup.substack.com/p/dont-merge-your-lora-adapter-into)
- Community practice reported on the Hugging Face forum: load the base in float16/bfloat16 (dequantized), merge, then quantize the merged model. Forum posts, not measured studies. — [HF forum: dequantize before merging QLoRA](https://discuss.huggingface.co/t/do-i-need-to-dequantization-before-merging-the-qlora/110175)
- LoftQ initialises LoRA to minimise quantization error for training on a quantized base; it is an initialisation, not a fix for merging. — [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization)
- Sequential LoRA training (RoBERTa-base, six tasks in a row): intruder dimensions accumulate with each task and LoRA "degrade[s] much more rapidly than full fine-tuning", worst at low rank. — [Shuttleworth et al. 2024](https://arxiv.org/html/2410.21228v3)
- Larger learning rate and more epochs add intruder dimensions, and intruder dimensions track forgetting, not task accuracy. — [Shuttleworth et al. 2024](https://arxiv.org/html/2410.21228v3)

### Inferences
- If the first LoRA is merged into a 4-bit base, the second LoRA trains against re-quantized weights that differ from the 16-bit merge by rounding error; the two stages then cannot be compared or reproduced exactly. Merging in 16-bit and saving that checkpoint as the new base avoids this.
- A second adapter trained on the merged model must always be loaded on that merged checkpoint, never on the original base; loaded on the original base it applies a correction computed for different weights. This follows from how LoRA is defined; no source measures it.
- After the first merge the teacher's change is a full part of the weights. A later LoRA (for example, further training of that teacher) stacks a second low-rank update on the first, which is the sequential setting Shuttleworth et al. measured as LoRA's weak point. Keeping the first adapter unmerged, or retraining a single adapter from the original base on the combined data, avoids stacking.
- Merge strength can be set by scaling the adapter before `merge_and_unload()`; for one adapter this is exact (section 5).

### Gaps
- The Hugging Face forum thread on merging successive LoRAs returned HTTP 403 and was not read. No measured study of "LoRA B trained on base+merged LoRA A" for LLMs was found beyond the RoBERTa sequential-task result.
- The Kaitchup measurements (unmerged vs merged-into-4-bit vs merged-16-bit-then-quantized) are paywalled; no open primary source with numbers was found.
- The retrieved part of the PEFT LoRA guide did not cover changing adapter scale at inference or merge time (e.g. a scale context manager); check the current PEFT docs before relying on a specific API.
