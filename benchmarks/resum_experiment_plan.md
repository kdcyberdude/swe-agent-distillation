# ReSum experiment campaign

Started 27 September 2026. The user authorized implementation, scheduling, execution, and delegation to Sol agents. The primary agent reviews experimental validity and results; additional user approval is not required for the stages below.

## Completion signal

The persistent Codex goal for this campaign stays **active** while experiments or analysis remain. I will mark it **complete** and send an explicit final result only after the following evidence is recorded in a final assessment under `benchmarks/results/resum/`:

1. The 262k append, 32k recent-history, and 32k ReSum comparisons have complete task-level outcomes and a reviewed summary-fidelity analysis. The actual 32k serving check is separately recorded.
2. Rank-32 BF16 LoRA at 32k has a measured six-GPU feasibility result, including gradient and adapter export/reload checks. If it cannot run, the report identifies the exact failing operation and tested recovery options; an OOM by itself is not a training result.
3. If feasible, genuine task rollouts drive resumed segmented-GRPO updates, an independent validation comparison, and a measured pilot. The larger local run follows if the pilot supports it; any decision to stop earlier is justified with recorded quality and cost evidence.
4. The report states the model and hardware configuration, reproducible artifact paths, task-quality and summary-fidelity results, token/context and wall-time costs, measured training throughput and projected larger-run duration, and a clear recommendation for this agent. It distinguishes a faithful local adaptation from an exact reproduction of unreleased paper training code.

A failed experiment remains a result to diagnose, not a completion signal. The final message will link the assessment and state explicitly whether ReSum is suitable here, what was actually trained, and what remains limited by hardware or unavailable source code.

**Resource allocation.** Use GPUs 0,1,5 (three RTX 5090s) and 2,3,4 (three RTX 4090s). Keep their inference servers separate so independent episodes can run concurrently. Each QAT comparison server admits two initial episodes, then four concurrent episodes after healthy completions. Those QAT servers have 262,144-token capacity; the recent-history and summary conditions enforce 32,768 tokens per request, including output allowance. The BF16 training collector and native serving checks use an actual 32,768-token server. GPU 6 is excluded. The feasible rank-32 training route uses GPUs 0,1,5 after their BF16 server exits while 4090 QAT evaluation can continue; the 5090 QAT half follows the prioritized training gates. The 5090 QAT server uses a 0.90 memory allocation and the 4090 QAT server 0.95.

The previous focused benchmark controllers finished before this campaign began. The campaign checks for active controllers, occupied ports, and foreign compute processes before starting. It does not terminate unrelated GPU work. A scheduler lock prevents duplicate campaign workers. The user service resumes valid completed episodes after restart and caps infrastructure retries; changed experiment code/configuration requires a new experiment ID.

| Stage | Work | Resources | Advancement requirement |
| --- | --- | --- | --- |
| API and integration checks | Exact token/logprob capture; forced repeated compaction on #3 `rich_3043` | One QAT replica on three 5090s | Correct request budgets, retained workspace, valid tool use, inspect summaries, fresh grading |
| Inference smoke | 8 tasks × append262k/recent32k/summary32k = 24 episodes | Two QAT replicas, up to 8 concurrent episodes total | Complete recorded results, no context overflow/errors, successful model calls |
| Native 32k compatibility | Isolated recent and summary episodes with actual server length 32768 | Three GPUs | Successful bounded requests and continuation |
| Training infrastructure probe | Frozen BF16 31B, rank-32 LoRA (alpha 64), sharded loading, 8k then 32k forward/backward, adapter export/reload | All six GPUs | Finite nonzero gradients, memory fit, export/reload equality; synthetic data is explicitly not RL evidence |
| Broader inference evaluation | 48 development tasks × 3 conditions × 2 seeds | QAT on three 4090s now; three 5090s after the training gates | Primary-agent assessment of smoke quality and summary fidelity, recorded against exact artifacts |
| Real training smoke | 8 training tasks × 4 fresh rollouts, 4 task groups per update, 2 updates | BF16 rollout and optimization phases alternate on three 5090s | Same numerical base, exact captures, mixed rewards, masked loss, adapter refresh and optimizer resume |
| Training pilot | 16 tasks × 4 rollouts × 2 epochs | Three 5090s | Real smoke passes; use measured step times and inspect validation results |
| Local training run | 64 tasks × 4 rollouts × 2 epochs | Three 5090s | Pilot improves validation enough to justify expansion; retain independent validation |

**Scheduling policy.** Stages start when their prerequisites pass and GPUs are available, rather than at fixed clock times. Run the small checks first, fix CPU-side issues while long inference jobs use the GPUs, and release inference weights before training. Inference episodes have a 90-minute wall limit and 60 model-call limit. The infrastructure probe has a four-hour maximum. The full 1,000-task paper workload is not queued: only 64 training tasks are currently reserved, and the expected cost needs a new measured assessment.

**Rank update, 28 September 2026.** The user selected LoRA rank 32. The queued probe and trainer defaults now use rank 32 and alpha 64, preserving alpha/rank = 2. All earlier GPU probe measurements below were at rank 16; rank-32 feasibility will be measured by the queued probe. Serve exported rank-32 adapters with an explicit `--max-lora-rank 32`.

**Smoke assessment, 28 September 2026.** The 24-episode v3 smoke passed request accounting and repeated compaction, with grader resolution of 7/8 append, 4/8 recent, and 5/8 summary. The [independent assessment](results/resum/resum-smoke-v3/scientific_assessment.md) found one length-limited summary that contained an unfinished code rewrite. The broader inference extension stays gated until the native 32k check finishes, malformed summaries are rejected with a bounded corrective retry, and targeted native-32k reruns verify both the failing case and a previously sound compaction case. The smoke sample does not establish a quality gain.

**Native serving check, 28 September 2026.** The four isolated episodes on an actual 32,768-token server all finished without context errors or reservation violations; three graded resolved. None reached the compaction trigger, so this proves serving compatibility only. A targeted compaction rerun remains necessary. The first handoff to the rank-32 probe hit residual owned vLLM worker PIDs immediately after server shutdown; systemd retry is expected to advance once the GPUs release. A bounded release-wait patch is prepared for application after the frozen campaign ends.

**Rank-32 probe and diagnostic, 28 September 2026.** The service retry started the six-GPU probe, but Triton Flex attention failed during its small CUDA parity preflight: the default head-512 forward kernel requested 102,400 bytes of shared memory against a 101,376-byte device limit. The BF16 31B model had not loaded. The failed attempt and logs are preserved under `results/resum/training_probe/`, and the campaign service is stopped. A bounded GPU-release wait, summary validation with one corrective retry, and rank-32 adapter provenance checks were applied and their focused tests passed. A separate native-32k compaction diagnostic is running on GPUs 0,1,5. On one 4090, smaller Flex tiles now compile through forward and backward, but their BF16 output/gradient parity with SDPA misses the prespecified gate; numerical diagnosis is in progress before the six-GPU probe is rerun. These synthetic checks are not task learning.

The completed smoke/compatibility campaign service is disabled after its failed probe, so a reboot cannot repeatedly relaunch it against changed source hashes. The isolated native-32k diagnostic has its own bounded user unit; the next probe uses the explicit archive-and-rerun action only after the numerical gate is reviewed and the GPUs are free.

**Attention gate update, 28 September 2026.** The initial randomly initialized two-layer parity case had unrepresentative, overly hot attention logits and large BF16 drift across SDPA, Flex, and eager backends. An actual-checkpoint test using Gemma's embedding, sliding layer 0, full layer 5, and final norm passed on a 4090 with Flex forward tiles 32×32 and backward tiles 16×16: final-output relative L2 was 0.42%; both tested q-projection gradient relative errors were below 1.5%, and cosines exceeded 0.9998. The revised trainer gate uses these weights and scale-free tolerances; 16 CPU tests pass. This establishes attention parity on a 1,056-token two-layer check, not 32k 31B training feasibility. The six-GPU retry remains next after the native summary diagnostic releases the GPUs.

The completed inference smoke and native serving check are archived. The transient native-32k summary diagnostic is current; the six-GPU probe retry follows after its GPU release and numerical review. The BF16 base-policy collection controller is prepared but inactive until those resources release and its gates pass. The larger evaluation, real updates, pilot, and local training run remain staged for assessment. A successful synthetic probe does not itself advance into a real training run.

**Later status, 28 September 2026.** The native-32k diagnostic completed both 60-call tasks with seven accepted compactions, no context-budget failures, and two grader-resolved outcomes; both agents exited at their call limit. Mechanical validity does not establish summary fidelity: the `rich_4070` summary omitted a failed edit, and an `httpx_3672` summary omitted shell diagnostics from a zero-exit file rewrite. A bounded source-frozen fidelity retest is now running on GPUs 0,1,5 after a first, episode-free launch was archived because its manifest captured a temporary scheduler source hash. The current manifest matches the restored scheduler source. The corrective prompt, compact command-result evidence, and unique request/capture index are applied; 34 focused tests passed.

The revised six-GPU rank-32 probe passed checkpoint-scale attention parity on all ranks, loaded BF16 Gemma 4 31B with 43,827,200 trainable LoRA parameters, and completed 8,192-token forward/backward on all six cards with finite nonzero gradients (about 22.3 seconds forward and 15.5 seconds backward). At 32,768 tokens, the 4090 ranks ran out of device headroom while CPU saved activations filled host RAM and swap; an NCCL all-gather timed out before any 32k result or adapter export. The bounded unit was stopped and its attempt retained under `results/resum/training_probe/`. This is a failure of the tested offload configuration, not a demonstrated hardware-independent limit. A smaller guarded memory diagnostic is being prepared before any further six-GPU attempt. Real task rollouts, optimizer updates, and a full-run ETA remain unmeasured.

**Memory measurement, 28 September 2026.** A frozen one-4090, two-layer BF16 rank-32 diagnostic at 8k used 0.495 GiB of pinned CPU saved tensors and peaked at 9.39 GiB GPU memory; its logs, SHA manifest, and [interpretation](results/resum/training_probe/saved_tensor_8k_4090_v2_review.md) are retained. The current 60-layer checkpoint boundaries plus fixed final norm imply about 126 GiB of six-rank CPU saves at 32k before FSDP and other overhead. A simplistic 354 GiB extrapolation of the two-layer record incorrectly multiplies the one final norm by 30 and is not the expected demand. The failed full-model 32k attempt reached roughly 223 GiB host shared memory, leaving a material unexplained gap. A guarded, six-rank **8k-only** full-model tensor-count patch is applied and its 16 CPU tests pass; it awaits the 5090 fidelity retest's GPU release. The retest's first task preserved the zero-exit shell diagnostic and marked its edit unverified, but later failed grading due to a separate `rich/console.py` syntax error; the control task is still running.

**Bounded recovery gates, 28 September 2026.** A real-weight, one-4090 final-norm checkpoint test at 8k preserved the tested outputs and LoRA gradients while reducing CPU activation saves from 0.495 to 0.249 GiB; [review](results/resum/training_probe/final_norm_candidate_review.md). A separate real-weight four-layer group checkpoint test preserved all tested LoRA A/B gradients and output at 1,056 and 8,192 tokens. At 8k, saved bytes fell from 704,730,112 to 440,488,960, with candidate peak allocated GPU memory 0.243 GiB higher in the sequential test; [review](results/resum/training_probe/group_checkpoint_candidate_review.md). Extrapolating this local difference across 60 layers and six ranks suggests about 88.6 GiB less 32k CPU activation storage, but FSDP collective order and actual 32k fit are untested. The four-layer helper and probe-only integration patch remain unapplied while the full-model 8k baseline awaits the QAT retest's GPU release. A BF16 checkpoint-content digest now binds future collection to training; 32 focused CPU tests passed. No real rollouts or optimizer updates have been run.

**Latest measured gates, 28 September 2026.** The native-32k fidelity retest completed both targeted 60-call tasks and eight compactions, but an independent audit found two accepted `httpx_3672` summaries that omitted observed exit-124 tool timeouts and claimed verification. The original controller also had a false negative on a zero-exit `rich_4070` shell diagnostic. The timeout-aware acceptance guard is now applied and its 19 focused CPU tests pass; a replay of the exact failing prompts on an actual 32k server is in progress. This retest does not authorize the 48-task extension. The full six-rank rank-32 BF16 8k baseline passed forward/backward and measured 31.516 GiB total CPU saved tensors, projecting 126.064 GiB at 32k for that component alone. A subsequent full-model four-layer grouped checkpoint 8k run completed backward on the 4090 ranks but failed the preset 1 GiB reserved-memory headroom guard before gradient reduction or optimizer step; no 32k grouped result exists. A smaller grouped candidate and isolated unpinned-offload diagnostic are being reviewed before another six-GPU run. All these memory probes use synthetic tokens and do not establish RL learning.

The exact native-32k replay has since finished: at `httpx_3672` source end 94, the first summary was rejected for omitting exit 124 and the corrective summary accurately retained the timeout and unverified status. At source end 90, both attempts were rejected; the retry named exit 124 but still asserted a successful request without a successful later test. The replay's live model card reported 32,768 tokens. This proves the guard can stop those misleading summaries, not that the affected task would now resolve. The broader quality extension remains gated pending an end-to-end graded retest. A two-rank real-weight FSDP2 slice on 4090s found exact output and LoRA gradient parity for two- and four-layer grouped checkpoints. At 8k its GPU reserved peaks were 16.371 GiB baseline, 17.643 GiB grouped-two, and 18.775 GiB grouped-four; this motivates the next bounded full-model two-layer check but is not a full-model capacity measurement.

An isolated six-rank 8k run with pageable CPU saved-tensor copies passed with the same finite gradient norm and 31.516 GiB counted saves as pinned offload. Forward time increased from about 16.1 to 21.7 seconds; the observed system `MemAvailable` drop was smaller, but the runs had different starting states. The subsequent isolated 32k pageable run completed **forward on all six ranks**, counting 21.003 GiB saved tensors per rank (126.017 GiB total) while system `MemAvailable` remained about 94 GiB and the process cgroup peaked at 151.142 billion bytes under its 192 GiB cap. The 4090 ranks peaked at 21.596 GiB allocated and 22.771 GiB reserved of about 23.52 GiB, leaving under the preset 1 GiB reserve; the guard stopped **before backward**. No 32k training step or optimizer update has passed. Allocator headroom recovery is being assessed under a separate bounded probe. The source-end-90 corrective summary prompt has been tightened and awaits a new native-32k replay.

The allocator-trim variant subsequently passed the pre-backward free-memory check after releasing unused CUDA cache (about 7.75 GiB free on each 4090), but **backward OOMed on all six ranks** during checkpoint recomputation. The first 4090 traceback names the trainer's FP32 LoRA delta multiplication in `q_proj`, which requested a 2.00 GiB temporary with about 1.60 GiB device free. Its cgroup peak stayed near 71.1 billion bytes, so this failure is device memory rather than host capacity. A chunked LoRA delta that preserves FP32 parameters is being tested on real-weight slices before any further full-model retry. A revised native-32k prompt replay at source end 90 has now passed the mechanical guard and retained both exit-124 results plus unverified status, but its explanation of the parser `ValueError` may overstate a server defect; a fresh graded episode remains necessary.

**Bounded LoRA diagnostic, 28 September 2026.** An opt-in 1,024-token chunked FP32 LoRA delta passed real-weight slice parity and a complete six-rank 8k synthetic optimizer step. All six ranks matched the prior global LoRA gradient norm (51.346001); counted saved tensors remained 31.516 GiB across ranks, while the 4090 peak reserved memory fell slightly to about 20.95–21.01 GiB on two of the ranks (one rank recorded 22.289 GiB). The isolated full-model 32,768-token retry again completed forward on all six ranks, but backward OOMed in Gemma RMSNorm's FP32 square on the 4090s (2.00 GiB request with about 1.25 GiB free) and in MLP work on the 5090s. The process cgroup peaked near 105.14 billion bytes under its 192 GiB cap. This shows the LoRA change removed the earlier failure site but **does not make 32k BF16 training fit**. The manifests and logs are under `results/resum/training_probe/full8k_chunked_unpinned_v1*` and `full32k_chunked_unpinned_trim_v1*`. A fresh held-out native-32k graded agent rerun is now running; the BF16 rollout gate stays locked until its quality and summary fidelity are independently reviewed.

An isolated norm/MLP sequence-chunk candidate failed its preset 0.5% relative-L2 parity gate on real-weight two-layer outputs or gradients at both 1,056 and 8,192 tokens, and its 8k GPU allocated peak increased by 1.028 GiB; it was rejected before a full-model run. An attempted recompute-only variant violated non-reentrant checkpoint tensor-count consistency. Wrapping backward in pageable `save_on_cpu` saved zero recompute tensors in a separate real-weight test and did not lower peak GPU memory. Their pinned assessments are `patches/resum_norm_mlp_chunk_assessment.md` and `results/resum/training_probe/backward_save_on_cpu_assessment.json`. A narrowly scoped FSDP2 CPU parameter-offload candidate is under review against the remaining device-memory limit; it has no full-model fit result yet.

The FSDP2 partial parameter-offload candidate passed both one-rank and two-rank real-checkpoint slice gates with bitwise equal outputs and LoRA gradients. In the two-rank test on RTX 4090 GPUs 2 and 3, offloading one of two representative layers lowered allocated GPU peak from 6.717 to 6.269 GiB per rank, with an approximately matching process RSS increase. Mixed CPU/GPU AdamW state stepped, and local safetensors shards returned to CPU after reshard. The [two-rank assessment](patches/resum_fsdp_cpu_offload_two_rank_assessment.md) records these checks. The planned full-model diagnostic opts into CPU offload of 24 of 60 layers, projected to move 21.821 GiB of shards across six ranks to host RAM. Neither slice gate proves a 32k full-model fit, so the six-rank 8k and 32k diagnostics remain the next gates after the QAT episode releases GPUs 0, 1, and 5.

The first-24-layer six-rank 8k diagnostic then passed a complete synthetic optimizer step with the unchanged global LoRA gradient norm 51.346001 and counted saved tensors 31.516 GiB across ranks. Peak reserved memory on 4090s fell to 17.322 GiB from roughly 20.95 GiB without parameter offload; forward/backward times were about 22.1/16.5 seconds. Its isolated 32k counterpart completed forward on all six ranks with 21.003 GiB saved tensors per rank and about 70 GiB system `MemAvailable` on 4090 ranks after forward. Backward still OOMed on all 4090s in Gemma MLP SiLU (1.31 GiB request, roughly 0.28 GiB free). The cgroup peak was 168.612 billion bytes under its 192 GiB limit; see `results/resum/training_probe/full32k_fsdp24_chunked_unpinned_trim_v1_assessment.json`. This does **not** establish a 32k BF16 fit. An additional bounded first-48-layer offload test is being prepared because the post-forward host reserve can potentially accommodate more CPU shards; its cgroup margin must be checked before backward.

The guarded first-48-layer six-rank 8k diagnostic passed a complete synthetic optimizer step with the same global gradient norm, 51.346001, and 31.516 GiB saved tensors; a captured 4090 rank reserved 13.545 GiB. The 32k diagnostic used a 224 GiB cgroup cap, no swap, and separate per-rank logs. All six ranks passed forward and the pre-backward collective guards (at least 49.685 GiB system `MemAvailable`, 38.232 GiB cgroup headroom, and 15.377 GiB trimmed GPU free across ranks). Backward then OOMed on the three 4090 ranks while allocating 336 MiB in Gemma MLP `down_proj`, with about 100–140 MiB device free; there was no 32k optimizer step. The exact manifests and assessment are under `results/resum/training_probe/full8k_fsdp48_chunked_unpinned_v1*` and `full32k_fsdp48_chunked_unpinned_trim_v1*`. A diagnostic-only first-60-layer CPU parameter-offload candidate is under review against the measured host and cgroup reserves. These remain synthetic memory tests, not task learning.

The first-60-layer 8k diagnostic passed all six optimizer steps with the same global gradient norm and about 11.54–11.64 GiB peak reserved on the 4090s. The 32k first-60 diagnostic passed forward with 38.896 GiB minimum system availability and 26.986 GiB minimum cgroup headroom before backward, then OOMed in the 4090 MLP elementwise product: a 1.31 GiB request with 1.14 GiB device free and 0.30 GiB PyTorch reserved but unallocated. Its [assessment](results/resum/training_probe/full32k_fsdp60_chunked_unpinned_trim_v1_assessment.json) establishes no 32k optimizer step. A bounded `cudaMallocAsync` retry failed its **pre-forward cgroup guard**, not an optimizer operation: cold checkpoint file cache charged to that unit left 95.953 GiB cgroup headroom against the 144 GiB guard, despite 165.741 GiB system availability. A diagnostic-only cgroup file-cache reclaim before model forward is being reviewed to make a final allocator test reproducible. The production train-step candidate remains unapplied and requires a successful full synthetic 32k step first.

The final six-rank `cudaMallocAsync` retry passed forward and pre-backward guards but still OOMed on 4090 ranks during backward; its cache-reclaim attempt was negligible because that launch did not charge checkpoint cache to the unit. The [assessment](results/resum/training_probe/full32k_fsdp60_chunked_unpinned_trim_async_reclaim_v1_assessment.json) closes the current six-GPU memory-recovery path. A better mixed-hardware layout uses only RTX 5090 GPUs 0, 1, and 5 for BF16 training while the RTX 4090 group evaluates inference. Its three-rank, first-60-layer 8k diagnostic passed a complete synthetic optimizer step, and its **32,768-token diagnostic also passed forward, backward, and optimizer update on all three ranks**, concurrently with the 4090 QAT evaluation. The 32k global LoRA gradient norm was 70.758156, maximum reserved 5090 memory was 28.922 GiB, three-rank saved tensors totaled 63.008 GiB, maximum forward/backward times were 34.24/57.43 seconds, and minimum pre-backward system/cgroup reserves were 101.284/97.754 GiB. The [three-rank assessment](results/resum/training_probe/full32k_fsdp60_5090only_trim_v2_assessment.json) proves a **synthetic** 32k optimizer step, not adapter export/reload, real segmented GRPO, or task improvement. Adapter export and the real three-rank train-step are the next gates; the 4090 quality extension is running independently.

The fresh native-32k graded v1 rerun completed both 60-call tasks: #19 `rich_4070` was unresolved with one accepted, semantically sound summary; #16 `httpx_3672` resolved but never compacted, with peak prompt usage 21,096 below the frozen 24,576 trigger. Its controller correctly set `integrity_valid=false` because the intended httpx summary-fidelity test did not occur. The [independent assessment](results/resum/resum-native32k-graded-quality-v1/independent_assessment.md) preserves the distinct conclusions. BF16 rollout collection remains locked while a fresh targeted httpx run with a lower recorded trigger is prepared; the v1 resolved grade cannot be credited to ReSum when no summary was used.

**Data and comparisons.** `resum_plan.json` freezes the 24-episode experiment; each condition is balanced four/four across GPU types. All conditions use temperature 0.6, top-p 0.95, seed 42, output allowance at most 8192, and the same observation bounds and task budgets. Complete source messages are retained separately from the active model context. Hardware-specific elapsed times are descriptive; they are not an unconfounded comparison of condition speed. The 8-task sample diagnoses the pipeline and does not establish an accuracy improvement.

The append condition uses the common observation bound; it is not byte-for-byte identical to earlier historical runs. Short-context modes can additionally shorten an oversized newest observation to fit the request, so analysis must inspect that fallback if quality drops. Reports must distinguish completed/grading-finished episodes from formal submissions and limit exits, include separate summary token costs, and identify which tasks actually triggered compaction.

`resum_task_splits.json` reserves 64 training tasks and 12 validation tasks, excluding all 48 development IDs. Its 8-task training subset uses reference-patch size only to keep the first run bounded, without selecting by agent results. The eligible remaining population contains FastAPI and Rich tasks; this limits domain coverage. Validation IDs are not used for this campaign's training or prompt tuning, although the repository has earlier benchmark exposure to this development corpus.

**Recorded checks before campaign launch.** The API returned complete reasoning/tool token IDs and selected log probabilities with prompt counts matching `/tokenize`. The forced-compaction coding check produced two summaries, preserved its patch, and passed the fresh `tests/test_console.py` grader in 172 seconds. It reached its deliberately short 20-call cap rather than formally submitting. A URL-routing error in the first attempt and a provider-specific token-field mismatch were found and fixed; original attempts are retained. The primary agent inspected the summaries against the preceding tool actions. The initial six-GPU training probe loaded the BF16 model successfully, then exposed an unmaterialized model buffer before its first forward pass. This is an implementation failure to fix, not evidence of a GPU capacity limit or successful training.

**Execution and monitoring.** The completed smoke campaign used `gemma-swe-resum.service`, which is now stopped and disabled after its failed probe and source changes. The native-32k summary diagnostic has its own transient user unit. A proposed `gemma-swe-resum-base-rollouts.service` is prepared but not enabled: its controller first requires the native diagnostic's valid report, a terminal six-GPU probe status, inactive prior services, free GPUs 0–5, an open port, Docker, and the local BF16 checkpoint. It then serves BF16 Gemma on GPUs 0,1,5 at an actual 32k limit, freezes source and logical server manifests, validates one task #104 `rich_3067` seed-42 rollout and exact capture, and collects the remaining first four-task × four-seed base batch. It does not start an optimizer or pilot. Larger evaluation and real RL require recorded primary-agent assessments tied to output hashes. A failed mechanical check stops advancement and preserves logs.

The initial `resum-smoke-v1` attempt failed during 4090 server startup: its 0.90 memory allocation provided 10.09 GiB of KV cache against a 10.82 GiB requirement for 262k capacity. It produced no task results. Those logs remain intact. The corrected `resum-smoke-v2` used 0.95 on the 4090 group and otherwise kept the same settings. Two short-context episodes submitted correct patches, but an agent-generated infinite Python loop stalled an append-history episode. The attempt was stopped and preserved as pilot evidence. `resum-smoke-v3` added a uniform 300-second container-side command deadline with a ten-second termination grace period and completed the comparison.

During that CPU-side correction, early six-GPU training probes took priority on the idle GPUs. The second probe passed loading and the 8k forward pass, then ran out of memory during checkpoint recomputation in backward on all three 4090s. The third probe enabled CPU activation offload at 8k as well as 32k and an expandable CUDA allocator. All six ranks passed the 8k forward/backward step: maximum forward 14.80 seconds, backward 21.69 seconds, and peak allocated memory 19.34 GiB. The 32k forward then failed in scaled-dot-product attention on the 4090s. It did not reach adapter export. The comparison was restarted while a memory-efficient attention backend is investigated. These attempts have isolated logs and are not task-learning evidence.

## Training-time projection

**Current resource schedule, 28 September 2026.** The six-rank 32k BF16 route
failed backward on the 4090 ranks after first-60-layer CPU offload, including
the bounded allocator retry. A separate three-rank route on physical RTX 5090
GPUs 0, 1, and 5 completed a synthetic 32k optimizer step while the RTX 4090
GPUs 2, 3, and 4 ran QAT inference. The three-rank adapter export/reload gate is
running. The 4090 group is already collecting its frozen 144 inference
episodes. After export/reload and trainer source freeze, the 5090 group collects
16 genuine BF16 base-policy rollouts under an actual 32k server. The first and
resumed real training updates then use the 5090 group while 4090 evaluation
continues. The 5090 half of the 48-task QAT comparison follows BF16 collection
and the prioritized training gates. Pilot and larger training stages advance
only after real capture, mixed-reward, adapter refresh, and held-out quality
gates pass. This schedule supersedes earlier references to six-GPU training
and to waiting for both inference groups before training.

**Evaluation interpretation.** Compare the three QAT arms by matched task and
seed, and report the summary-arm subset with actual compactions separately.
The extension uses a 262k-capacity server with logical 32k request limits, so
its quality and cost results do not by themselves establish actual 32k serving.
The native 32k diagnostics supply the separate serving check. The BF16 training
rollouts use a different base checkpoint and sampling configuration; QAT arm
rates cannot serve as a BF16 pre-training control. A BF16 matched held-out
comparison is required before attributing any quality change to training.
Our local summary policy is Gemma itself. The paper's strongest results use
a separately trained ReSumTool-30B, whose weights are still unreleased in the
[official README](https://github.com/Alibaba-NLP/DeepResearch/blob/main/WebAgent/WebResummer/README.md)
as checked on 28 September 2026. A summary-fidelity failure here limits this
local self-summary configuration; it does not isolate the effect of the
paper's specialized summary tool.

**Three-rank gate result, 28 September 2026.** The full 32,768-token synthetic
rank-32 optimizer step, 168 MB PEFT adapter export, and exact same-process
reload verification passed on all three 5090 ranks; see
`results/resum/training_probe/full32k_fsdp60_5090only_trim_export_v3_assessment.json`.
The pre-reload memory cleanup reduced reserved GPU memory from 28.8–28.9 GiB
to 2.76 GiB and left at least 27.57 GiB device free. A separate BF16 vLLM
server loaded that adapter at rank 32, produced different prompt scores from
the base model, and served a request with 32,767 prompt plus one output token
under an actual 32,768-token limit; see
`results/resum/training_probe/vllm_adapter_gate_v1_assessment.json`. These
prove infrastructure and serving compatibility for a synthetic adapter, not
ReSum training or task improvement. The source-frozen 16-rollout BF16 base
collection has started on the 5090 group while 4090 QAT evaluation continues.

**Predeclared long-context fallback.** The current first four training tasks
were chosen for a bounded capture smoke and may not reach the 24,576-token
compaction trigger. After all 16 finish, first check for a task group with
four exact rollouts, mixed terminal rewards, and at least one accepted
compaction. If none exists, collect a separate four-seed BF16 group for
#129 `rich_4079` from the frozen training split, without changing the current
batch. It was chosen using historical QAT prompt-length metadata (first
24,576-token crossing at call 37; 40,013 peak) and a seven-line reference
patch; no task grade was used for selection. This is a prediction of likely
long context, not evidence that BF16/32k will compact or that rewards will be
mixed. Keep any additional batch under a new manifest and recheck those two
properties before claiming a ReSum-specific training test. If this task also
fails the compaction gate, the next predeclared training-only candidate is
#61 `fastapi_14349` (historical crossing at call 58, peak 53,370). A one-task
mixed-reward smoke is diagnostic and its adapter is discarded; the planned
four-task update restarts from the base policy.

**Collection restart, 28 September 2026.** A host restart interrupted the
BF16 and 4090 QAT collectors. Their frozen source hashes matched on recovery;
completed episodes were retained, interrupted attempts were archived, and
both services resumed under the original manifests. The host-restart cause is
unconfirmed. The [recovery record](results/resum/recovery_2026-09-28.md)
tracks the service and server instances. Both unfinished services are enabled
for reboot recovery and must be disabled when their batches finish.

**Partial BF16 input gate, 28 September 2026.** The four completed #104
`rich_3067` base rollouts passed production exact-capture conversion and the
independent CPU input gate. They contain 79 calls and 16,827 action tokens,
but all four resolved and none compacted. They therefore supply no GRPO
advantage or ReSum-specific training signal. The [preflight record](results/resum/training_collection/base/partial_rich_3067_input_preflight.md)
preserves the prepared-input hash. The frozen 16-rollout collection and QAT
comparison remain active; no real optimizer step has run.

The completed #124 `rich_3944` group also passed exact-capture conversion:
four unresolved rollouts, three accepted compactions, 110 calls, and 78,912
action tokens. Its [preflight record](results/resum/training_collection/base/partial_rich_3944_input_preflight.md)
shows that it has no within-task reward variance despite compaction. The first
eight base rollouts therefore contain no informative GRPO group. The two
FastAPI groups and the predeclared long-context fallback remain to be checked
without changing the live collector's frozen source.

**Later partial evidence, 28 September 2026.** The first two #63
`fastapi_14360` BF16 seeds also resolved without compaction, bringing the
initial collection to 10/16 complete. Their remaining seeds and the four #86
`fastapi_15280` seeds are still required before choosing a real diagnostic
group. In the separate QAT comparison, #16 `httpx_3672` seed 42 finished
unresolved in `summary32k` after five accepted compactions; its patch contained
a literal `</output>` line left by a zero-exit shell command with warnings,
and grading failed with `SyntaxError` at that line. The matching `append262k`
seed resolved. The [manual fidelity review](results/resum/resum-48-v1/httpx_3672_summary_fidelity_review.md)
shows that later summaries omitted the warning and dropped the pending syntax
check. This is a concrete self-summary failure in one episode, not yet a
paired aggregate or proof that compaction alone caused the loss. The
[read-only triage script](patches/resum_48_summary_triage.py) now flags shell
diagnostics for manual review across completed summary episodes.
An additional [#24 `fastapi_14512` seed-42 audit](results/resum/resum-48-v1/summary32k_fastapi_14512_seed42_audit.md)
finds two accepted summaries that retain the observed missing OpenAPI
discriminator but omit assertion failures printed by zero-exit shell scripts.
The final patch contained only reproduction scripts and grading failed on a
more specific callable-discriminator case. The record does not establish that
compaction caused that failure; it does show another case where shell exit 0
masked an error that the retained summary did not carry forward.

The full #63 `fastapi_14360` four-seed group subsequently passed production
capture conversion and the independent CPU gate. It has 121 calls, 88,680
action tokens, all four rewards 1.0, and no compaction; see its
[preflight record](results/resum/training_collection/base/partial_fastapi_14360_input_preflight.md).
The first 12 BF16 rollouts therefore contain no mixed-reward, compacted task
group. Only #86 `fastapi_15280` remains in the original batch; the fallback
decision waits for its four completed grader results.

The first completed #86 seed, 43, did compact twice and its summaries
faithfully reported the local commands and passing reproduction, but the
held-out `tests/test_vibe.py` failed because the patch did not accept
`prompt=`. The [seed-43 fidelity audit](results/resum/training_collection/base/fastapi_15280_seed43_fidelity_audit.md)
separates summary fidelity from the unresolved task grade. This supplies a
real post-compaction capture; mixed rewards remain unknown until the other
three #86 seeds finish.

The completed #86 seeds 42 and 44 also each compacted twice and failed the
held-out `test_vibe.py` prompt case. Seed 42 rejected `prompt=` in
`FastAPI.vibe`; seed 44 forwarded it to `APIRouter.get`, which rejected it.
An [independent audit](results/resum/training_collection/base/fastapi_15280/BF16_86_seed42_44_audit.md)
traces their four accepted summaries to the visible message ranges. It also
finds that seed 44's second summary called a cleanup verified although the
resulting patch deleted about 5,500 source lines. This is a summary-fidelity
issue, while the wrong `vibe` behavior directly explains the observed grader
failures. At 15/16 completed rollouts, seed 45 alone can make #86 a mixed
reward group; the fallback decision remains pending its grader result.

**Frozen base batch complete.** Seed 45 also finished unresolved with two
accepted compactions. The 16-rollout prepared input is
`results/resum/training_collection/base/prepared_rollouts.json` (SHA256
`f194dd2addc24bac7e574e78049c1b80cab547c43b9753375b7c17d61baf7f99`).
The independent input gate found four homogeneous groups: #63 and #104 were
4/4 resolved without compaction; #86 and #124 were 0/4 resolved with eight
and three compactions respectively. Thus no original group has a nonzero
within-task GRPO advantage. The frozen controller stopped successfully; the
predeclared training-only #129 `rich_4079` fallback is now the next collection
gate under a fresh unadapted BF16 server and an isolated output root.
The [seed-45 audit](results/resum/training_collection/base/fastapi_15280/seed_45_summary_audit.md)
finds two largely source-faithful accepted summaries; the second labels its
unresolved questions too confidently. Its held-out failure is the same
`prompt=` signature error as seed 42. This separates the observed coding
failure from the summary-fidelity concerns in the other seeds.

At four task groups and four rollouts per group, each optimizer update consumes 16 complete trajectories. The real smoke is 32 rollouts and two updates; the 16-task, two-epoch pilot is 128 rollouts and eight updates; the 64-task, two-epoch local run is 512 rollouts and 32 updates. They require fresh rollout collection between updates.

Measure collection wall time, all conditioning-token forward/backward time, optimizer time, server/model transitions, and validation separately. On the same three-5090 schedule, a first projection is `32 * mean_pilot_update_cycle_seconds + validation_seconds`, with cycle time including collection and transitions. Also report the spread across pilot cycles and sequence-length bins. Four times the total eight-update pilot is a rough cross-check, not a guaranteed completion time. The bounded smoke tasks may be shorter than the full training population.

The synthetic probe uses 256 selected loss tokens per sequence. Its timing establishes a lower-cost infrastructure measurement; it must not be extrapolated directly to a real 8192-output-token call or a complete rollout. A full-run ETA remains unmeasured until successful real collection and optimization are available.

```bash
systemctl --user status gemma-swe-resum-base-rollouts.service --no-pager
benchmarks/agent-env/bin/python benchmarks/resum_base_campaign.py dry-run
benchmarks/agent-env/bin/python benchmarks/resum_base_campaign.py status
uv run --no-project --python benchmarks/agent-env/bin/python benchmarks/resum_experiments.py status
journalctl --user -u gemma-swe-resum-base-rollouts.service -n 40 --no-pager
```

Artifacts live under `benchmarks/results/resum/`, with independent run directories, manifests, source hashes, request/capture logs, patches, test outcomes, and stage records. Timing estimates will be revised from completed trajectories and genuine optimizer steps, rather than multiplying inference throughput by an assumed training factor.

**Real-update gate, 28 September 2026.** The isolated #129 `rich_4079` fallback finished four graded rollouts with rewards [0, 0, 1, 1], three accepted compactions, 192 calls, and 80,916 action tokens. Its first rank-32 three-5090 training launch loaded the model but stopped before an optimizer step at the raw-logprob parity gate. The [token-level follow-up](results/resum/training_steps/real_parity_diag_rich_4079_rank32_v2_assessment.md) reproduced the 0.53289-nat maximum drift across all ranks and found four of 96 sampled ratios already outside the configured [0.8, 1.2] clip interval. The gate remains in force while HF SDPA/Flex versus vLLM is diagnosed.

An independent sampling audit found vLLM inherited `top_k=64` from Gemma's generation config for every frozen BF16 base and fallback call. Captured raw logprobs precede this filter, so those records do not provide exact behavior-policy probabilities for on-policy GRPO. All BF16 training groups used in an update must be recollected under a new manifest with top-k disabled. A BF16-only explicit-request patch is staged while the source-frozen QAT comparison runs; a separate server-side generation-config override can enable immediate isolated recollection without changing the QAT runner. The existing rollouts remain valid diagnostic and grader evidence, not valid GRPO old-policy inputs. No real optimizer update or measured real-training ETA exists yet.
