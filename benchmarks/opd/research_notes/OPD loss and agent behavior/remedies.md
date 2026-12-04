# Remedies and Recipes for On-Policy Distillation (OPD) of Small Multi-Turn Tool-Use Agents

Context: teacher Inkling-2-Mini (frozen), student Gemma 4 E4B with LoRA r32, constant lr 2e-5 with AdamW. Rollouts use T=1.0, a 200 tool-call budget, and compaction at about 14k tokens. The loss is the per-token importance-weighted (clip 0.8-1.2) teacher-minus-student logprob gap, token-mean over the whole update, with 8 episodes per update. Symptoms: episodes grow to the tool budget, task success falls, and repetitive turns dominate the training signal.

Note on sources: many 2026 sources are arXiv preprints and are not peer reviewed. Numbers were read from the paper text (HTML, or PDF converted to text) unless a line says otherwise.

## Q0. Is our failure pattern documented? (diagnosis that motivates the remedies)

### Takeaway
Yes, in two separate forms. (a) Multi-turn OPD shows "trajectory-level KL instability": KL grows with turn index, and success can collapse to near zero for small students. (b) Token-level reverse-KL OPD has a self-reinforcing repetition loop: repetitive tokens get larger advantages, and once they are common they dominate the update, so length runs to the cap and accuracy drops. Our setup combines both risk factors: long horizons, a small student, and token-mean loss over 8 episodes.

### Cited Findings
- TCOD: under vanilla OPD on ALFWorld with a Qwen3-30B-A3B-Instruct teacher, the trajectory-level KL of Qwen3-0.6B/1.7B students "escalates rapidly, and the task success rate collapses to near-zero." Per-turn KL "consistently increase[s] with the turn index," which the authors call compounding error amplification. Initial KL is about 1000 versus about 60 after convergence. In their words: "For small students, this is catastrophic." — [TCOD, arXiv 2604.24005](https://arxiv.org/pdf/2604.24005)
- Guided-OPD: teacher perplexity on student-generated tokens rises with turn index ("small student errors compound across turns"). Going from 100 to 200 training steps reduces it only marginally. — [Guided-OPD, arXiv 2606.15912](https://arxiv.org/html/2606.15912v1)
- STRIDE: the teacher's per-turn endorsement is "locked to the first erroneous action rather than to turn index or trajectory length." Once a student prefix leaves the teacher's support, the teacher signal stops being reliable. — [STRIDE, arXiv 2609.14636](https://arxiv.org/pdf/2609.14636)
- The OPD advantage is the token-level A = log π_T − log π_θ. In their analysis, repetitive tokens get about 4–9× larger advantages than regular tokens. After collapse, about 30% of tokens are repetitive, so they dominate the update and form a self-reinforcing loop. Within about 30 steps, the truncation rate goes to about 1 and the repetition rate to 0.3–0.6, and MATH500 accuracy drops at the same step. — [Demystifying OPD: Length Inflation, arXiv 2604.08527](https://arxiv.org/html/2604.08527)
- With Qwen3-1.7B as student and Qwen3-8B as teacher (unnormalized Top-20 reverse KL), response length and "wait"/"maybe" tokens spike around step 700. By step 1000 output is repetitive and Math500/AIME accuracy is near 0. — [Many Faces of OPD, arXiv 2605.11182](https://arxiv.org/html/2605.11182)
- Teacher conditioned on student prefixes degrades: Qwen3-14B scores 62.1% standalone but 46.0% when conditioned on 1.7B-student prefixes (GPQA-D). — [Many Faces of OPD](https://arxiv.org/html/2605.11182)

### Inferences
- In a loop, the teacher's next-token prediction conditioned on a repetitive context probably also favours continuing the repetition, because copying is likely under the context. The per-token gap then gives positive advantage to repeated turns. With token-mean over the update, long looping episodes contribute the most tokens and so dominate the gradient. This is consistent with the 2604.08527 mechanism, but our setup has not verified it.
- A 200-call budget is far beyond the horizons where these papers saw collapse (ALFWorld 30–50 steps, WebShop 15, τ²-bench). Our horizon is several times longer, so the compounding should be at least as severe.

### Gaps
- None of these papers studies SWE agents with 100+ tool calls specifically. The closest are τ²-bench (STRIDE) and ALFWorld/WebShop/ScienceWorld.

## Q1. Mixing task (outcome) reward with the teacher KL signal

### Takeaway
Combining them is now standard in large production recipes and in multi-turn agent OPD papers. Two common forms: (a) add a GRPO outcome advantage to the per-token reverse-KL advantage (MiMo MOPD, ATOD); (b) GRPO loss plus a k2 KL-to-teacher loss term (KDRL). Folding the summed KL into the scalar reward collapsed in KDRL. ATOD's anneal, which shifts weight from OPD to reward over about 80 steps, beat pure OPD and pure GRPO for 0.6B–4B agents.

### Cited Findings
- MiMo-V2-Flash MOPD (production recipe that includes SWE and tool-use teachers): token advantage = sg[log(π_domain_teacher/π_θ)] + α·Â_ORM, where Â_ORM is an outcome-reward (e.g., GRPO) advantage. The loss is token-averaged with a truncated importance weight: tokens whose train/inference ratio falls outside [ε_low, ε_high] get weight 0. The α and ε values are not stated in the text. The pipeline is general SFT, then domain-specific RL/SFT teachers, then MOPD. — [MiMo-V2-Flash report, arXiv 2601.02780](https://arxiv.org/html/2601.02780v1)
- In the MOPD paper, the student matches or exceeds the teachers on most benchmarks, with regressions on SWE-Bench Verified (−0.8) and IFBench (−2.2). The MiMo blog claims it needs less than 1/50 of the compute of SFT+RL pipelines. — [MOPD, arXiv 2606.30406](https://arxiv.org/pdf/2606.30406); [MiMo MOPD page](https://mimo.xiaomi.com/paper/mopd)
- ATOD (multi-turn agents; Qwen3-0.6B/1.7B/4B students): A_t = κ(s)·A^OPD_t + ρ(s)·A^GRPO_t. κ decays linearly from 1.0 to 0.1 and ρ rises linearly from 1.0 to 2.0, both over 80 steps. There is no separate KL penalty. Success rates (OPD → ATOD): 67.73 → 70.62 (0.6B), 64.91 → 71.58 (1.7B), 68.13 → 71.06 (4B). GRPO alone gave 33.17 / 40.30 / 68.93. Other settings: lr 1e-6, group size 8, 150 steps, train T=1.0, eval T=0.4, max env steps 50/4/15. — [ATOD, arXiv 2606.27814](https://arxiv.org/html/2606.27814v2)
- ATOD also reweights the OPD term per turn with T-DUR, w_k = 1 − (1 − d̃_k)(1 − h̃_k). Here d_k is the mean |student − teacher| logprob on the turn's tokens and h_k is the mean student NLL, both min-max normalized within the trajectory. — [ATOD](https://arxiv.org/html/2606.27814v2)
- KDRL (math, R1-Distill-1.5B): reward shaping with the summed token log-ratio "collapsed early." A joint loss (GRPO − β·k2-KL to the teacher) was stable. β defaults to 2e-3; annealing is β = max(5e-3 − 5e-5·step, 1e-3). The k2 estimator beat k3 by about 1.4 AIME24 points. Masking KD on positively rewarded responses gave comparable accuracy with more than 10% shorter responses. AIME24: KDRL-anneal 42.9, KD-RKL 41.0, GRPO 38.3, SFT 33.5. — [KDRL, arXiv 2506.02208](https://arxiv.org/html/2506.02208v1)
- G-OPD frames OPD as dense KL-constrained RL in which reward and KL are weighted equally. It generalizes the weighting with a reward scaling factor; the ExOPD variant extrapolates and can exceed the teacher. — [G-OPD, arXiv 2602.12125](https://arxiv.org/html/2602.12125)
- The Orchard agentic framework reports that adding a JS-divergence OPD loss to outcome-reward GRPO beat outcome-only GRPO (seen in a search snippet; numbers not verified). — [Orchard, arXiv 2605.15040](https://arxiv.org/pdf/2605.15040)
- Thinking Machines lists combining OPD with RL rewards only as future work and did not test it. — [Thinking Machines, On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)

### Inferences
- An outcome term directly penalizes long, failing, looping episodes that pure OPD can reward. Rewarding only test-passing episodes (or adding a soft length penalty, Q4) gives the gradient a direction that the per-token teacher gap does not provide. For our setup, the closest-matching recipe is ATOD/MOPD-style advantage addition: per-token OPD advantage plus a group-normalized outcome advantage broadcast to every token of the episode.
- GRPO needs groups: several rollouts per task. With 8 episodes per update, that means something like 2 tasks × 4 rollouts or 1 × 8.

### Gaps
- No public α value for MiMo MOPD was found. No source combines OPD with reward at a 200-tool-call SWE horizon.
- No Qwen3-Coder, Kimi K2 or GLM-4.5 OPD-plus-reward recipe details were fetched in this pass. Qwen3's report describes pure OPD, not OPD plus reward (Q2).

## Q2. SFT warmup on teacher trajectories before OPD

### Takeaway
Standard practice. Every flagship recipe starts OPD from an off-policy-distilled or SFT checkpoint: Qwen3, Thinking Machines, MiMo, and STRIDE's math experiment. Direct OPD on a far-from-teacher student is reported as unstable. Several papers find that SFT warmup, or keeping a small SFT term during OPD, specifically stops length and repetition inflation.

### Cited Findings
- Qwen3's strong-to-weak distillation runs off-policy distillation first (teacher outputs in think and no-think modes), then on-policy distillation. Qwen3-8B: off-policy only 55.0/42.8 AIME'24/'25; then RL 67.6/55.5 (17,920 GPU-h) versus OPD 74.4/65.5 (1,800 GPU-h). — [Qwen3 Technical Report, arXiv 2505.09388](https://arxiv.org/html/2505.09388)
- Thinking Machines: Qwen3-8B-Base was first full-SFT'd on about 400K OpenThoughts-3 prompts (about 60% AIME'24). OPD then reached about 70% in about 150 steps of 64 prompts × 4 samples. They estimate about 9–30× less compute than extrapolated SFT. — [Thinking Machines, On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Fine-tuning the student on teacher traces before OPD "stabilizes response length and lets OPD improve accuracy." Direct OPD on Qwen3-1.7B-Base sometimes produced garbled, non-English output that gave the teacher little usable signal. — [Many Faces of OPD, arXiv 2605.11182](https://arxiv.org/html/2605.11182)
- Stable-OPD fixes length inflation with L = L_OPD + λ_gold·L_SFT(golden solutions) + β_KL·KL(student ‖ initial checkpoint); numeric λ_gold and β_KL are not stated. Ablation at 1.5B: OPD 28.0 → +KL 29.7 → +KL+SFT mixture 35.7. At 7B: OPD 43.8 vs Stable-OPD 47.6 (GRPO 45.5, SFT 44.1). In their setup, SFT used 33k prompts and OPD the other 13k. — [Demystifying OPD, arXiv 2604.08527](https://arxiv.org/html/2604.08527)
- MiMo-V2-Flash runs general SFT (millions of samples, cosine lr 5e-5 → 5e-6, batch 128) before MOPD. — [MiMo-V2-Flash, arXiv 2601.02780](https://arxiv.org/html/2601.02780v1)
- In STRIDE's math experiment, the student was "SFT-initialized on OpenThought3-8B reasoning traces" before OPD. — [STRIDE, arXiv 2609.14636](https://arxiv.org/pdf/2609.14636)
- TCOD-B2F and Guided-OPD are both ways to inject teacher trajectories inside OPD instead of a separate SFT stage (Q6). TCOD reports both variants beating SFT and vanilla OPD on ALFWorld: up to +15.71 SR over OPD and 2.97 fewer action steps. — [TCOD](https://arxiv.org/pdf/2604.24005)

### Inferences
- If Gemma E4B starts far from Inkling-2-Mini's tool-call format and behaviour (high initial KL), a short SFT on successful, trusted teacher trajectories is the most-cited stabilizer. Per project memory, only `trusted` episodes qualify, and the official-test-file rule applies. An alternative is a small concurrent SFT term on teacher trajectories (Stable-OPD mixture) or an anchor KL to the starting checkpoint.

### Gaps
- No source quantifies how far apart student and teacher must be before warmup becomes necessary. No SWE-agent ablation of warmup versus no warmup was found. TRL GKD and DistiLLM-2 docs were not fetched in this pass.

## Q3. Loss normalization (per-token vs per-sequence vs per-turn) and length bias

### Takeaway
Our "mean over all tokens in the update" is DAPO-style token-level normalization. DAPO chose it to penalize long gibberish and repetition in RL with a sequence-level reward. With a per-token OPD advantage that is positive on repeated tokens, though, it gives looping episodes weight proportional to their length. Agent-OPD papers reweight per turn (T-DUR) or cut the exposed trajectory (TCOD, STRIDE). Discount factor 0 (per-token reward only) is the Thinking Machines default.

### Cited Findings
- DAPO: sample-level averaging (GRPO's per-response 1/|o_i|) gives each token in a long response less weight. DAPO argues this "fails to penalize gibberish and repetition in long responses" and leads to unhealthy entropy and length growth, so it uses token-level averaging (sum over all tokens / total tokens). — [DAPO, arXiv 2503.14476](https://arxiv.org/html/2503.14476)
- Dr. GRPO: GRPO's optimization bias "artificially increases response length (especially for incorrect outputs)." Dr. GRPO is an "unbiased" fix. Only the abstract was fetched; the full paper is commonly described as dropping the 1/|o_i| and std normalization in favour of a constant normalizer. — [Dr. GRPO, arXiv 2503.20783](https://arxiv.org/abs/2503.20783)
- In 2604.08527 and 2605.11182, the collapse happened with per-response 1/|o_i| averaging. Normalization choice alone therefore does not prevent the repetition loop; the advantage itself is biased toward repetition. — [Demystifying OPD](https://arxiv.org/html/2604.08527); [Many Faces of OPD](https://arxiv.org/html/2605.11182)
- Fixes for collapse in Many Faces of OPD: stop-gradient Top-K (stable at K=5); renormalized Top-K; the sampled-token policy-gradient form (similar to stop-gradient Top-1). Unmodified Top-1 and non-stop-gradient Top-20 reverse KL collapsed. — [Many Faces of OPD](https://arxiv.org/html/2605.11182)
- Thinking Machines uses a discount factor of 0 (each token optimizes only the next-token reverse KL) and found that values above 0 did not help. — [Thinking Machines OPD](https://thinkingmachines.ai/blog/on-policy-distillation/)
- ATOD T-DUR scales the per-turn OPD weight using within-trajectory min-max normalized disagreement and uncertainty. — [ATOD](https://arxiv.org/html/2606.27814v2)
- STRIDE reports most informative supervision is in each turn's prefix ("within-turn: prefix dominates"), and the signal fades after the first erroneous action. — [STRIDE](https://arxiv.org/pdf/2609.14636)

### Inferences
- Candidate changes for our setup: normalize per episode (or per turn) before averaging across the 8 episodes, so one 200-call loop cannot contribute most of the tokens; cap the tokens or turns per episode that enter the loss; or mask turns after a detected OOD/loop point (see STRIDE in Q4). These follow from the findings above but have not been tested in any cited source for SWE.

### Gaps
- No paper directly compares token-mean, sequence-mean and turn-mean for multi-turn OPD.

## Q4. Episode length controls: tool budget, length penalties, truncation, early stop

### Takeaway
The best-supported controls are: (1) a turn-depth curriculum (TCOD: start at 1 step and grow it linearly during training); (2) online early termination when the teacher's cumulative per-turn logprob falls below a threshold (STRIDE), which keeps or improves quality at 2–4× speedup; (3) for RL-style rewards, masking truncated episodes (DAPO overlong filtering) and a soft length penalty.

### Cited Findings
- TCOD-F2B caps rollout depth at k = k_start + ⌊n/η⌋ for training step n. Example settings: k_start=1, η=2; η=3 and 6 also stabilize. Loss is summed only over the first k steps. It prevented the success collapse and KL escalation of Qwen2.5-1.5B on ALFWorld. TCOD-B2F instead lets the teacher execute the first L−k steps of a successful trajectory, and those teacher steps get no gradient. — [TCOD](https://arxiv.org/pdf/2604.24005)
- STRIDE adaptive early stopping: stop the rollout at the first turn K* where Σ_{j} l̄_j < λ, with l̄_j the mean teacher logprob of turn j's tokens. Agentic thresholds tested: λ ∈ {−1, −2, −3}; −1 was "unstable", −3 most conservative, −2 the default. The loss covers retained tokens, including the turn that triggered the stop. A prefix buffer caches prefixes whose turns all have l̄_k > α (α = −0.8) and restarts the next rollout of that task from the weakest correct turn. — [STRIDE](https://arxiv.org/pdf/2609.14636)
- STRIDE results (Qwen3-4B student, Qwen3-30B-A3B-Thinking teacher, τ²-bench retail): exceeds the 30B teacher at a 3.73× speedup, surpasses full OPD by +1.3 mean@16 at 2.34×, and keeps a 4.5× speedup in multi-teacher training. Fixed-budget truncation (Fast OPD, 5 turns) stayed below full OPD on average. Settings: lr 1e-5, batch 24, token-level OPD loss, max prompt 24K, max response 8K. — [STRIDE](https://arxiv.org/pdf/2609.14636)
- Related methods named by STRIDE: PruneOPD (truncates drifted rollouts by token-level student-teacher compatibility), TurnOPD (budgets rollout depth from turn statistics, arXiv 2607.05804), ReOPD (replays teacher prefixes). — [STRIDE related work](https://arxiv.org/pdf/2609.14636)
- DAPO overlong filtering (mask the loss of truncated samples) raised AIME24 from 30 to 36. The soft overlong punishment is 0 up to L_max − L_cache = 12,288 tokens, linear to −1 at 16,384, and −1 beyond (L_cache = 4,096). — [DAPO](https://arxiv.org/html/2503.14476)
- Thinking Machines: OPD can use partial rollouts because "the reward doesn't require a finished sequence," and distillation learns well at shorter context lengths. — [Thinking Machines OPD](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Guided-OPD reduced rounds by 6.0% on average versus vanilla OPD, and TCOD reduced average action steps by 2.97. — [Guided-OPD](https://arxiv.org/html/2606.15912v1); [TCOD](https://arxiv.org/pdf/2604.24005)

### Inferences
- For a 200-call budget, a STRIDE-style cumulative-teacher-logprob stop is directly implementable: we already compute teacher logprobs per turn. λ must be recalibrated, since STRIDE says "the appropriate scale of λ depends on the token length of the generation unit". It doubles as a loop detector, provided the teacher's logprob on repeated turns actually drops. Check this on our traces, because in-context copying can keep teacher logprob high on repeats. If it does not drop, add an explicit repetition detector (e.g., an identical tool call or output n times) that ends the episode and masks the repeated turns.
- With pure OPD, a truncated episode's tokens are still valid per-token targets (Thinking Machines). The problem is their weight. Keep the early turns and down-weight or mask the tail; if an outcome reward is added (Q1), apply DAPO-style masking or penalty to truncated episodes.
- A lower training tool budget, e.g. a TCOD-style schedule from about 20 calls up to 200, is the simplest version.

### Gaps
- No source specifies a loop/repetition detector for agent tool calls. STRIDE's λ scale on a 14k-compacted SWE context is unknown.

## Q5. Student sampling temperature, LoRA rank and learning rate

### Takeaway
Every OPD paper found trains at T=1.0 and evaluates lower (0.4–0.6). No source supports lowering rollout temperature as a remedy. LoRA, including low rank, matches full fine-tuning for policy-gradient training, with the best LoRA lr about 10× the full-FT lr. Typical full-FT OPD learning rates (1e-6 to 1e-5) map to about 1e-5 to 1e-4 for LoRA, so our 2e-5 is in range. LoRA tolerates large batches worse than full FT.

### Cited Findings
- Training rollout T=1.0 is used by ATOD (eval 0.4), Guided-OPD (eval 0.4), Demystifying OPD (eval 0.6), and Many Faces of OPD (top-p 0.95). — [ATOD](https://arxiv.org/html/2606.27814v2); [Guided-OPD](https://arxiv.org/html/2606.15912v1); [Demystifying OPD](https://arxiv.org/html/2604.08527); [Many Faces](https://arxiv.org/html/2605.11182)
- LoRA "fully matches the learning performance of FullFT when running policy gradient algorithms," even at rank 1. The optimal LoRA lr is about 10× FullFT (fitted 9.8×; about 15× for runs under about 100 steps) and nearly rank-independent. Apply LoRA to all layers, especially the MLP. Standard α=32. LoRA's gap to FullFT grows with batch size. — [Thinking Machines, LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- In Thinking Machines' OPD post, LoRA r32 trailed full FT by 13% after SFT but only 6% after OPD. Their RL-vs-distillation comparison used r128. — [Thinking Machines OPD](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Full-FT OPD learning rates in the literature: 1e-6 (ATOD, Guided-OPD, Demystifying OPD), 2e-6 (Many Faces; STRIDE math), 1e-5 (STRIDE agentic). Many Faces used cosine decay with 10% warmup; DAPO used constant lr with 20-step warmup. — sources above; [DAPO](https://arxiv.org/html/2503.14476)

### Inferences
- Temperature 1.0 is consistent with the literature, so lowering it is not a cited fix. Lowering rollout temperature also makes the samples off-policy for a loss that assumes on-policy sampling; the importance weight then has to absorb that.
- LoRA r32 at 2e-5 is not an outlier. To rule out lr, the cited evidence supports adding a short warmup or a modest decay rather than changing rank. If updates look too aggressive, try a lower lr such as 1e-5, which is about 10× the 1e-6 full-FT agent-OPD rate.

### Gaps
- No ablation of OPD rollout temperature (e.g., 0.7 vs 1.0) was found. No LoRA-specific multi-turn OPD study was found.

## Q6. Mixed student/teacher rollouts (teacher prefixes, interleaving, DAgger, intervention)

### Takeaway
Strongly supported for small agent students. Guided-OPD samples whole turns from the teacher with probability β, annealed from 1 to 0 on a cosine schedule over 80% of training. It reports +21% score and +25% success over vanilla OPD, with the largest gains at 0.6B. TCOD-B2F starts students from the tail of teacher successes. STRIDE restarts from cached good prefixes.

### Cited Findings
- Guided-OPD: each turn is generated by the teacher with probability β, otherwise by the student, on a shared history. β follows a cosine schedule from 1 to 0 over the first 80% of training, then pure OPD; linear and exponential schedules were worse. Objective: (1−β)·reverse-KL on student turns + β·forward-KL on teacher turns. Averaged over ALFWorld/ScienceWorld/WebShop: score +21.1%, SR +25.5%, rounds −6.0%; at 0.6B, SR +32.8%. With a 1.7B student it reached vanilla OPD's final ALFWorld success in about 2.5 h instead of about 10 h. The 4B student averaged 42.64 versus the 30B-A3B teacher's 41.40. Settings: lr 1e-6, batch 16 (train batch 64), 250 steps, T=1.0, max env steps 15–30. — [Guided-OPD, arXiv 2606.15912](https://arxiv.org/html/2606.15912v1)
- TCOD-B2F: the teacher executes the first L−k steps of a successful (pass@10-filtered) teacher trajectory and the student completes the last k steps, with k growing. Teacher steps get no gradient. On a hard ALFWorld split where the teacher fails at pass@10, TCOD-B2F surpasses the teacher (reported in the abstract). — [TCOD](https://arxiv.org/pdf/2604.24005)
- STRIDE prefix buffer: restart from the prefix up to the weakest teacher-endorsed turn of the previous rollout (α = −0.8 filter). The paper describes this as a data-driven curriculum that moves rightward through the trajectory as the student improves. ReOPD instead replays pre-collected teacher prefixes. — [STRIDE](https://arxiv.org/pdf/2609.14636)

### Inferences
- "Teacher intervenes when the student loops" is the natural combination of STRIDE's OOD trigger and Guided-OPD's teacher turns. When the cumulative teacher logprob (or a repetition detector) fires, hand the next turn(s) to the teacher instead of ending, and mask or forward-KL those turns. No paper tests exactly this, so it is an extrapolation. It needs the teacher to serve generation, not only scoring.

### Gaps
- No source tests teacher intervention triggered by loops specifically. No cost numbers were found for teacher generation at SWE scale.

## Q7. Group size, episodes per update, and data scale in successful runs

### Takeaway
Successful runs use far larger batches than 8 episodes: TM OPD 256 rollouts per step; STRIDE 24; ATOD 16–128 tasks × 8 rollouts; Guided-OPD 64; Many Faces 64 prompts × 1 sample. Pure OPD needs no group (1–4 samples per prompt). Adding outcome reward needs about 8 per group.

### Cited Findings
- Thinking Machines OPD: 64 prompts × 4 samples = 256 rollouts per step, about 150 steps (about 77K prompts) after SFT on about 400K. — [TM OPD](https://thinkingmachines.ai/blog/on-policy-distillation/)
- STRIDE agentic: batch 24, lr 1e-5. — [STRIDE](https://arxiv.org/pdf/2609.14636)
- ATOD: group size 8, train batch 16 (ALFWorld/WebShop) or 128 (Search-QA), 150 steps. — [ATOD](https://arxiv.org/html/2606.27814v2)
- Guided-OPD: batch 16, train batch 64, one rollout per task, 250 steps. — [Guided-OPD](https://arxiv.org/html/2606.15912v1)
- Many Faces: OPD 64 prompts × 1 sample (GRPO 32 × 8). Demystifying OPD: 64 × 4 on 13k prompts. DAPO: 512 prompts × 16. — [Many Faces](https://arxiv.org/html/2605.11182); [Demystifying OPD](https://arxiv.org/html/2604.08527); [DAPO](https://arxiv.org/html/2503.14476)
- LoRA's gap to full FT grows with batch size, so very large batches are less favourable for LoRA. — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)

### Inferences
- With 8 episodes per update and token-mean loss, one or two runaway episodes can supply most of the tokens in an update, which matches the observed "signal dominated by repetitive turns." Raising episodes per update (to about 16–32, as in STRIDE and Guided-OPD), or normalizing per episode, reduces the impact of single outliers. Episodes can be made cheaper with TCOD/STRIDE truncation.

### Gaps
- No agent-OPD source reports a batch-size ablation. Teacher-trajectory data scale for SWE SFT warmup is not documented in the fetched sources.
