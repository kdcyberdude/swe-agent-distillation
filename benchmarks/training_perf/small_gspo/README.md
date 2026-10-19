# Small Gemma E2B GSPO

This maintained recipe preserves the retained LongBench-v2 GSPO workload:
two natural near-32K documents, a 32,768-token combined cap, G=8, rank32/alpha64
adapters on all seven original projection targets, temperature 1, native EOS,
AdamW8bit at 5e-5, weight decay 0.001 and two warmup updates. Rewards remain binary
answer correctness, answer format and 0.25 Brier calibration. All responses and
zero-variance groups count. GSPO uses equal response weights and the complete
response's length-normalized importance ratio, clipped at 0.9997/1.0004, beta 0.
Sampled action IDs and behavior log probabilities are retained for every G8
group and matched to the shuffled B1 learner rows. A no-op final logits
processor reads native sampling scores, retaining one vocabulary tensor and
consuming no random numbers. The loss receives those actual old probabilities;
this matters when actor and optimized learner arithmetic differ.
The original BF16 reduced-precision accumulation correction is confined to
native head backward; its hook restores body and actor precision immediately.
Gemma's original non-reentrant shared-KV checkpoint graph remains intact.

`small_gspo_run.py` prepares immutable source-pinned queue plans and runs them
in the existing read-only training runtime. Six DDP ranks use GPUs 0–5; GPU6 is
excluded. Artifacts, caches and retained failures belong on `/alex`.

Start with the CPU contracts, then a bounded pilot. A profiled pilot is
diagnostic. Sustained qualification requires a separate 900-second interval
after warmup, covering generation, rewards, policy scoring, learner backward,
optimizer, communication and waits. Report all minute windows, six-board energy
and measured DRAM/PCIe bytes over the same interval. Useful FLOPs exclude padding,
checkpoint recomputation and frozen weight gradients. Performance, numerical
accuracy and held-out learning quality are separate qualifications.
The explicit `sustained_mfu50_qualified` readout requires a strict lower bound
above50% across the600-second interval and in each of its ten minute windows, finalized
same-window hardware evidence, actual behavior densities, nonzero numerical
gates and genuine updates on all six ranks. It does not establish held-out quality.

```sh
export UV_CACHE_DIR=/alex/gemma_swe_artifacts/small_gspo_20261015/cache/uv
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest -q benchmarks/training_perf/test_small_gspo.py
uv run --no-project python benchmarks/training_perf/small_gspo_run.py prepare --label small-gspo-baseline-pilot-v1 --mode pilot
uv run --no-project python benchmarks/training_perf/small_gspo_run.py prepare --label small-gspo-bmm-sustained-v1 --mode sustained --candidate bmm --profile-warmup --balanced-groups --batch-5090
uv run --no-project python benchmarks/training_perf/small_gspo_readout.py benchmarks/results/training_perf/gpu_queue/jobs/LABEL --output /alex/gemma_swe_artifacts/small_gspo_20261015/LABEL/readout.json
```

The generated plan records the input/model identity, exact sources, cost bound
and decision. Submit its `queue.json` using `gpu_queue.py enqueue`; inspect queue
status at admission and completion. Do not replace an existing label or stop
another workload to make room.

The opt-in `bmm` candidate retains native efficient global forward, then uses
the SFT causal-prefix matrix-multiply backward. Local attention uses the native
causal 512-token FlashAttention primitive. A nonempty right-padded completion prefix
is mandatory; future padding cannot affect valid queries. Every nonzero
candidate update requires fresh actual-input forward and Q/K/V VJP checks
against FP64, including the local 512-token boundary. No frozen-MLP optimization is
used because these GSPO MLP adapters are trainable.
The pilot-only `--candidate score` keeps the same primal and local operation,
using fused score packing with FP32 key/value-gradient accumulation for global
backward. Both-architecture retained full-length VJPs passed their declared
gates; every pilot still requires fresh actual-input local/global FP64 checks.

`--balanced-groups` permutes the same six original groups to put the three
slower document B groups on 5090s. Each group's original seed follows its logical
identity; all 48 responses retain equal global weight. `--batch-5090` generates
two responses at a time only on 32GB 5090s after the first warmup cycle. The 24GB
4090s keep the original single-response memory envelope. Padding after native
EOS receives no useful FLOP credit, and every response remains in its G8 group.
Vectorized sampling changes RNG consumption order, so identical seed labels do
not imply byte-identical rollouts. Sampling settings and response weights stay
fixed; any learning-quality comparison needs its own matched evaluation.
These opt-in placements require actual whole-cycle capacity/timing evidence;
the retained 4090 batch-two OOM is not evidence of capacity on 5090.

`--profile-warmup` profiles one native learner in the first LR0 warmup cycle,
then enables the candidate for subsequent cycles. This profile ends before
measurement. The 900-second counter window starts after cycle 3; compilation,
loading and warmup remain separately visible in whole-job time. The separate
`--profile` pilot option makes the run diagnostic. A plain preparation command
does not enqueue or launch a job.
The installed TRL constructor accepts only `steps_per_generation=8`; it infers
the six-rank generation batch 48. Passing both constructor fields is rejected.
The CPU suite exercises that exact installed dataclass logic against the
worker's arguments while bypassing unrelated host device initialization.

Queue ingress is a stable maintained controller; editable preparation code
is not a live worker dependency. The generated source directory is immutable,
so preparing the next candidate does not invalidate an earlier queued run.
Readouts retain conservative completed-event 600-second MFU bounds alongside
the 900-second phase-interpolated estimate and same-window hardware counters.
They cannot promote a failed job, a profiled measurement, missing source
snapshots or a token-level objective.
The original native `old=None` approximation is a separate control; it cannot
qualify the actual-behavior GSPO target even when its throughput exceeds 10%.
Zero incoming gradients remain explicit in the numerical records; their VJPs
cannot establish nonzero-gradient accuracy. Milestone qualification requires
nonzero local and global VJP gates on all six ranks. Whole-job wall time includes
model loading, compilation, warmup and export, separately from the fixed interval.
Zero-gradient checks retry on later learner rows until a nonzero check passes;
every attempt keeps a distinct tensor file and its numerical record.

The source objective is [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071).
The installed TRL/Unsloth implementation and effective config are retained with
each run; operation-level checks do not establish learning quality.

`--profile-generation` is a pilot-only diagnostic. It records native prefill and
decode CUDA stream spans during the second G8 group on every rank, with bounded
prefill/first-16-decode traces on ranks0 and2. Spans include launch gaps, and
traced calls include profiler overhead. It can accompany `--profile` for a
learner trace; neither measurement qualifies sustained throughput.

`--decode-graph` is an experimental, pilot-only launch optimization. It captures
the native text decoder after three ordinary decode calls, while leaving the
host PLE lookup, masks, output head and sampler native. Each generation call owns
its graph and current adapters; the graph is released before learner execution.
Capture and the first subsequent replay must exactly match native hidden states
and all fifteen local/global KV cache tensors and length counters. Initial
output proofs and failed cache states are retained. This path has CPU cache
bookkeeping tests but requires GPU execution, complete-cycle timing and quality
qualification before promotion. It cannot be combined with generation profiling.

`shared_queries.py` is an isolated experimental binding, not a runner option.
For completion-only loss, it removes prompt query rows after layer14 while
preserving the full differentiable keys/values reused by layers15–34. The suffix
starts at the final prompt token, which predicts the first completion token.
`test_small_gspo_shared_queries.py` checks outputs and all parameter gradients on
a tiny actual Gemma model with eager/SDPA attention and with/without checkpointing.
Its double matrix multiplies isolate the dependency proof from shape-dependent
FP32 reduction rounding; this is not a BF16 numerical or training-quality gate.
Actual BF16 gradients, clipping decisions and reduced useful-FLOP accounting
must be qualified before integrating this path into a benchmark.
Its separate inference-prefill mode keeps the last query after the shared-KV
boundary. CPU checks cover B1/B2, all fifteen static-cache tensors, unused cache
capacity and the next native decode. This mode is also not wired into the runner.
`shared_query_probe.py` compares full-model BF16 outputs and adapter policy-logp
VJPs on retained positive/negative-advantage responses at one common checkpoint.
It retains actual behavior probabilities, native softcap30 and B1 head chunking,
checks sequence ratios and clipping decisions, and stops on a numerical failure.
The diagnostic does not perform updates or establish held-out quality. Its
separate controller permits one queue-assigned 5090 for at most600 seconds.

`--grouped-decode` is an experimental actor-only option for a bounded pilot. It uses the retained
inference-only D512 grouped-KV kernel and checks every global layer's first
actual actor decode against FP64. `test_small_gspo_grouped_decode.py` covers
distinct batch masks, exclusions, soft-bias rejection and the grouped reference.
The retained-input screens passed on SM89/SM120, including B1/B2 and distinct
valid prefixes. These operation results do not qualify actor trajectories,
whole-cycle throughput or held-out training quality. Prefill and learner paths
remain native to their selected baseline. Prompt-query selection remains isolated.

`probe_controller.py` admits a one-GPU retained-input decoder probe through the
canonical queue. It checks the assigned UUID and source hashes, runs the pinned
worker in the existing read-only runtime with a 180-second limit, and removes
its owned container on completion or failure. Probe artifacts remain on `/alex`;
operation timing and numerical checks do not qualify an actor or GSPO cycle.

`saved_attention.py` is an isolated selective-checkpoint binding that retains
native global attention results through decoder replay. Its CPU structural
check preserves outputs and every gradient exactly; full-model BF16 and memory
checks are separate prerequisites for integration. `actor_probe.py` qualifies
short native/graph and grouped/graph actor pairs before a six-rank pilot.

The isolated local/global prefill probes validate every supplied mask entry
before testing native sliding-window FlashAttention or native causal efficient
attention on the occupied prompt prefix. They retain actual actor operands,
full output comparisons and selected FP64 references. The streaming-attention
probe separately tests the existing BF16 SFT attention provider on actual GSPO
forward/VJP inputs. None of these standalone screens qualifies full-cycle MFU.
