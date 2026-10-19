# Large Gemma 31B QAT GSPO

`large_gspo_prepare.py` freezes a six-GPU recipe using the local Gemma4 31B
QAT W4A16 checkpoint, factory25's native packed forwards/BF16 input VJPs,
rank32 q/v LoRA and native CUDA AdamW at1e-5 with gradient
clipping1.0. The combined prompt/completion cap is32768; the two retained
LongBench-v2 questions each supply31488 real prompt tokens. There is no padding
credit, response filtering, or reference answer in the prompt.

The `large-gspo31b-resident-sustained900-20261015-v1` run qualified the>10% MFU
milestone on2026-10-15. Its fixed first600 post-warmup seconds include a complete
fresh sampled cycle and a nonzero optimizer update on every GPU. The lower and
upper completed-event work bounds both equal12.62294%; no partly overlapping
phase contributes to this result. Useful FLOPs are an architecture estimate,
while energy and memory/PCIe traffic come from hardware counters.

| Fixed600-second result | Measured evidence |
| --- | --- |
| Conservative useful MFU | **12.62294%** |
| Complete sampled cycle / real global updates | 596.77s /1 |
| Six-board energy / average power | 1.35120MJ /2.25200kW |
| Sum of per-GPU average DRAM traffic | 2151.16GB/s |
| Sum of per-GPU average PCIe read+write traffic | 16.7300GB/s |
| Minimum byte-counter coverage in any one-minute GPU window | 59.9755s of60s |

All15 minutes of the900-second measurement passed energy/counter
validation. Its uniformly allocated phase estimate is11.5702% MFU, distinct
from the conservative600-second bound above. The job closed after three real
updates, including warmup; all220 final adapter tensors and Adam states were
identical across the six replicas. The third update also exercised norm1
gradient clipping (incoming global norm3.3482). Training quality and
time/energy to equivalent held-out quality remain unqualified.

The admitted resident learner uses GPU W4 shards, four-layer checkpoint groups,
CPU group boundaries and replicated adapters. It averages gradients across all
six ranks separately for each response, before BF16 response accumulation.
The unchanged native FSDP learner remains the matched numerical control.

The GSPO adaptation has two responses per rank, with independently seeded
six-rank rollout groups. This is a distinct cohort from the E2B G8 recipe and
the historical binary-reward31B GRPO timing slice. Fresh GSPO runs use the
established correctness + answer-format +0.25 Brier-calibration reward. Every
response stays in its sampled group, including zero-variance groups. The loss
uses one length-normalized complete-response importance ratio, clips it at
.9997/1.0004, and averages responses equally; beta is0. Native sampled behavior
probabilities, temperature1, top_p1, EOS and the1024-token generation cap remain
unchanged. See [GSPO equations5–7](https://arxiv.org/html/2507.18071v2).

The `native` learner is a corrected FP32/BF16 numerical control from the
retained RL pipeline. The default `native_pack` attention adapts the qualified
SFT native-order forward and joined dual-BF16 backward to lengths1–32768.
The opt-in `sft_fused` learner reuses the large SFT local
D256/window1024 FlashAttention and global D512 efficient-attention kernels.
Before model loading, all six GPUs must pass predeclared2% relative-L2 FP64
forward and Q/K/V VJP gates, including129/257/1037-token irregular tails.
These operation gates do not establish full-model gradient parity or held-out
training quality. Bounded CUDA events retain attention forward/backward times;
whole-learner timings also include offload, FSDP and waits.

The additional opt-in `--reuse-mlp` retains one native gate/up sibling output
within each original1024-token MLP tile. It uses the existing SFT source-inverse
binding, preserves each represented output and its independent dense input VJP,
and retains at most44MiB. Evaluate it separately against unchanged retained
groups before promoting a combined candidate. `--profile` records the first
learner backward on rank2, including recomputation/offload; timing is diagnostic.

The first full `sft_fused` replay passed all six GPUs' paired FP64 operation
gates (maximum relative-L2 error0.00352 under the unchanged0.02 limit), but its
first learner pass took about604s versus roughly585s in the retained control.
It was stopped before the second pass and remains an uncompetitive candidate.
`--attention native_pack` adapts the qualified SFT native-order forward and
joined dual-BF16 GEMM backward by changing only length admission to1–32768.
`large_gspo_probe.py` screens this route at the full synthetic32768 shape before
another expensive model load. The all-six operation screen completed in51s:
global backward fell from14.59–20.93s to4.15–4.90s; all six FP64 gate sets passed.
These are cold full-shape wall times, not whole-cycle MFU. The fresh sampled
pilot produced naturally different rewards, but its first learner pass still
took497s (533s on the profiled rank). It hit its207GiB host-RSS guard during the
second response and did not complete an optimizer update. Inputs and partial
results are retained. Profiler records now export and release after the first
backward; consumed response graphs release before the next allocation.

The `--resident-learner` experiment composes the existing large-SFT
canonical GPU W4 shards, four-layer checkpoint schedule and CPU group boundaries.
Inner replay stays on GPU. LoRA remains replicated and each response receives
its original six-rank gradient average before BF16 response accumulation. The
earlier version retained blanket CPU offload and was stopped as uncompetitive.
Replay diagnostics have a1200s bound and cannot establish complete-cycle MFU.
`large_gspo_state_compare.py` compares the matched first adapter and Adam states
under a predeclared2% relative-L2 limit per tensor; it does not qualify quality.
Sampled resident runs require that passed report via `--resident-admission`
and retained native actor probes via `--actor-control-job`. Admission binds the
model, runtime source hashes, dependencies and attention/MLP configuration.
Fresh actor prefill/decode outputs must match the retained native bytes exactly.
Before generation, quiescent raw GPU storage retires to immutable CPU staging;
a fresh checked transport restores it before learning. This keeps the original
decode-cache capacity available. Allocator bounds are28GiB on5090 and22GiB on4090.

The closed native learner replay completed a real update on all six ranks,
with global pre-clip gradient norm0.27245. Its response passes took522s and562s.
For these initial groups, six responses have zero advantage, four nonzero
responses are clipped, and two contribute gradients. All remain in the batch.
This sensitivity to narrow sequence clipping is retained as a quality limitation.

The matched resident replay completed both response passes in322s, a3.36×
learner speedup. All220 adapter and Adam-state tensor comparisons passed the
predeclared2% relative-L2 threshold: maximum errors were1.787% for adapters,
0.279% for first moments and0.646% for second moments. The five other replicas
matched rank0's adapter bytes exactly. Peak owned host RSS fell from195.6GiB
to68.0GiB in these matched runs.

The separate fresh one-cycle pilot also passed on all six GPUs: maximum cycle
time569.19s, learner passes163.9s and156.7s, global gradient norm0.2724541,
adapter delta0.0495323. Native actor128-token prefill and cached single-token
decode gates passed exactly. Raw-weight retirement/restoration passed. The
source-identical sustained successor is `large-gspo31b-resident-sustained900-20261015-v1`;
it passed the closed-run readout described above. Its fresh-process peak owned
host RSS was179.6GiB; the68.0GiB figure above concerns learner-only replay.

Evidence is retained under `/alex/gemma_swe_artifacts/large_gspo_20261015/`:

| Receipt | Meaning |
| --- | --- |
| `sustained900-readout-v1.json` | Passed fixed600 MFU, all minute windows, same-window hardware energy/bytes |
| `resident-first-update-comparison-v4.json` | Matched adapters, Adam moments, source/config admission |
| `resident-full-pilot-admission-v2.json` | Fresh sampled cycle, actor checks and actual update |
| `replicated-final-state-audit-v1.json` | All220 adapters and Adam states identical after three actual updates |
| `resident-gpu-backward-profile-readout-v1.json` | Bounded-memory analysis of the retained backward trace |
| `initial-objective-audit-v1.json` | Zero-advantage, clipped and active responses without filtering |
| `sustained-objective-audit-v1.json` | All36 actual responses retained across three updates |
| `first-principles-cycle-budget-v2.json` | Useful-work budget and measured costs on both GPU architectures |

Start with CPU checks:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest -q benchmarks/training_perf/test_large_gspo.py
```

The execution optimization diagnostics have additional CPU checks:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest -q \
  benchmarks/training_perf/test_large_gspo_prefill.py \
  benchmarks/training_perf/test_large_gspo_saved_tail.py \
  benchmarks/training_perf/test_large_gspo_replay_compare.py \
  benchmarks/training_perf/test_large_gspo_prepared_snapshot.py \
  benchmarks/training_perf/test_large_gspo_actor_prefill_probe.py \
  benchmarks/training_perf/test_large_gspo_prefix_cache.py \
  benchmarks/training_perf/test_large_gspo_prefix_probe.py \
  benchmarks/training_perf/test_large_gspo_qv_reuse.py \
  benchmarks/training_perf/test_large_gspo_group1.py \
  benchmarks/training_perf/test_large_gspo_prefill_aligned.py \
  benchmarks/training_perf/test_large_sft_qv_reuse.py \
  benchmarks/training_perf/test_large_sft_tail_checkpoint.py
```

`large_gspo_prefill_probe.py --prepare LABEL` freezes a300-second all-six
operation screen comparing the original actor's local SDPA route with bounded
visible-key spans at the same head8/query512 geometry. Both routes use efficient
SDPA and predeclared FP64 gates, including full-context selected rows. This
candidate is not installed in the actor. `large_gspo_saved_tail.py --prepare
LABEL` freezes a1200-second retained-group learner trial that saves the last
decoder graph in each original four-layer checkpoint group. It preserves native
arithmetic, the MLP checkpoint tiles, all responses and the original reduction.
Preparation does not enqueue either job; submit its generated queue manifest
after checking local admission. Both trials retain private sources and results.

Use `large_gspo_replay_compare.py --control JOB --candidate JOB --output REPORT`
to compare the saved-tail trial with the retained resident control
`large-gspo31b-resident-mlp-replay-20261015-v4`. It checks complete groups and
likelihoods, raw gradients, adapters and both Adam moments on every replica.
Exact equality is execution evidence; differences require numerical diagnosis.
Neither diagnostic establishes complete-cycle MFU or held-out training quality.
Current trial receipts and the50% cycle budget are under
`/alex/gemma_swe_artifacts/large_gspo_20261017/`; the saved-tail launcher uses the
existing `/alex/gemma_swe_artifacts/large_gspo_20261015/` artifact root.

`large_gspo_qv_reuse.py --prepare LABEL` freezes an independent1200-second
resident replay using the existing native Q/V sibling-reuse binding. It retains
at most256MiB of V outputs already produced by the original Q tile GEMMs; K,
input VJPs, checkpointing and reduction remain unchanged. The same exact replay
comparison accepts this isolated source pair and requires two complete reuse
receipts with every captured tile consumed. It cannot combine saved-tail and
Q/V changes or admit fresh generation.

The first saved-tail and Q/V replays completed in307.23s and311.66s versus the
fresh unchanged resident control's322.65s on rank0. Both match all6600 raw
gradient/adapter/Adam tensor bytes, recorded likelihoods and update metrics
exactly across six ranks. The fresh control restored missing historical raw
gradients; earlier partial state-only comparisons remain retained. These timings
and execution comparisons establish neither full-cycle MFU nor training quality.
The reports are `saved-tail-exact-replay-comparison-v1.json` and
`qv-reuse-exact-replay-comparison-v1.json` under the20261017 artifact root.

`large_gspo_group1.py --prepare LABEL` tests single-layer checkpoint groups with
the original four raw transport slots. It retains every decoder graph within
its outer backward replay, preserving original MLP checkpoints, all120 gathers
per response and the original reduction. Extra CPU roots remain subject to the
unchanged208GiB guard. Its exact replay comparison additionally requires two
complete60-group/120-window passes and120 restored decoder entries per rank.

For subsequent actor checks, `large_gspo_prepared_snapshot.py` builds a bounded
CPU hash index of an existing immutable prepared-weight snapshot. Its binding
reuses that file only when every current packed/scales tensor hash matches;
the original mmap reload and content checks remain. This avoids duplicating
roughly92GiB of prepared weights per six-rank diagnostic.
`large_gspo_actor_prefill_probe.py --prepare LABEL --operation-job JOB
[--snapshot-job JOB]` requires a successful synthetic attention receipt. It
uses fresh native snapshots by default (roughly93GiB across six ranks); optional
reuse requires a successful index and the unchanged indexed file to remain
present. The diagnostic uses native actor initialization and fresh paired
128-token/cached-decode controls, then compares actual local layers0/9/58 on both GPU architectures
during a native31488-token prefill and stops before sampling or training.
Native outputs continue through the model; this does not qualify a candidate
rollout or full-model training quality.
The first600s native-initialization attempt timed out before its paired actor
controls, at180.51GiB peak host RSS. The retry allows1200s under the same208GiB
and physical GPU-memory guards; its runtime AST is unchanged. The failed run
and `actual-prefill-timeout-retry-v3.json` provenance remain retained.

The first bounded-key synthetic screen passed all six GPUs and the fixed FP64
gates, with8.59–17.43x full-context operation speedup. Its full BF16 outputs
differ from native by about0.047% relative L2. `large_gspo_prefill_aligned.py
--prepare LABEL` screens retaining one fully masked key so key starts remain
on original512-token boundaries. CPU checks prove identical visible support;
full synthetic/native byte equality remains a separate GPU hypothesis.

`large_gspo_prefix_cache.py` is a CPU-tested cache-lifetime prototype for sharing
one prompt prefill between the two responses of an unchanged policy/group.
It copies native global/sliding KV tensors and metadata without mutable aliases;
sliding layers retain their full logical position after window truncation.
It is not installed in the actor. Actual full-context logits/cache comparisons,
host-memory and transfer costs remain unmeasured. Any future integration must
invalidate the prefix at every update/group and give the reused second prefill
zero executed-FLOP credit.

`large_gspo_prefix_probe.py --prepare LABEL --operation-job JOB --snapshot-job
JOB` prepares a subsequent native-actor check after the prerequisite receipts
pass. It compares a restored prefix and fixed two-token decode branch with a
second independent full prefill, after another branch has mutated its own cache.
Full KV bytes, positions, hidden states, vocabulary log-probabilities and CUDA
RNG state must match. The720-second worker retains at most one full CPU prefix
per rank and stops before sampling or training. This is an accuracy/lifetime
diagnostic; no cached prefill is used by a rollout and timing is not MFU evidence.

Prepare a fresh sampled pilot using the admitted resident configuration. Labels
must be new; preparation preserves existing experiments and does not enqueue:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/training_perf/large_gspo_prepare.py \
  --label large-gspo31b-pilot-new --attention native_pack --resident-learner --reuse-mlp \
  --resident-admission /alex/gemma_swe_artifacts/large_gspo_20261015/resident-first-update-comparison-v4.json \
  --actor-control-job large-gspo31b-native-pack-fresh-profile-20261015-v1 --updates 1
```

After reviewing that pilot, repeat with a new label and `--mode sustained`.
Submit the generated `queue.json` with `gpu_queue.py enqueue PATH`.
Check `gpu_queue.py status` at admission and completion. Jobs pin private
source snapshots, input bytes, model identity, GPU UUIDs and their cost decision.
Ordinary pilots have a3600s worker bound; sustained workers have7140s. Both reserve
24 CPU threads and208GiB host RAM. GPUs0–5 actually train; GPU6 is excluded.
All outputs, retained failures and per-run caches live under
`/alex/gemma_swe_artifacts/large_gspo_20261015/`, linked from the repository's
ignored results tree. Existing workers and shared installations are untouched.
Admitted resident pilots have a1200s worker bound and resident sustained workers
have a3540s bound, plus60s in the outer queue. The qualified fresh pilot cost
about9.5 minutes. Replay via `--replay-job JOB` is a single-update diagnostic:
it retains complete groups and behavior probabilities but cannot establish
end-to-end MFU. Use the fresh-calibration control
`large-gspo31b-native-pack-matched-control-20261015-v2` for matched comparisons;
the older binary-reward cohort has zero advantages throughout. Use
`large_gspo_profile_readout.py` with `uv --with ijson` for bounded-memory CPU
analysis of the exported Chrome trace; avoid Torch event materialization while
holding the six-GPU lease.

Sustained measurement begins after a full warmup cycle and spans900 wall
seconds, covering generation, rewards, policy scoring, learner, optimizer,
communication and waits. `large_gspo_readout.py --closed JOB --output REPORT`
validates closed six-rank evidence, source snapshots, common-window cumulative
board energy and99% DRAM/PCIe counter coverage. It also reports conservative
MFU bounds for the fixed first600 seconds and all ten minute windows. Partly
overlapping phases receive zero lower-bound credit; uniform interpolation is
reported separately as an estimate. Useful FLOPs exclude checkpoint replay,
padding and frozen weight gradients. The>10% milestone requires a conservative
lower bound, complete cycles and nonzero parameter updates; GPU busy percentage
does not qualify it. Held-out quality and fresh-process resume remain separate
qualification stages.

Reproduce the closed-run verification with:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/training_perf/large_gspo_readout.py \
  --closed benchmarks/results/training_perf/gpu_queue/jobs/large-gspo31b-resident-sustained900-20261015-v1 \
  --output /alex/gemma_swe_artifacts/large_gspo_20261015/sustained900-readout-recheck.json
```

For scale, with31488 prompt tokens and200 completion tokens, the architecture
estimate is85.24PFLOP per six-rank G2 cycle. Against1124.1TFLOP/s dense BF16
capacity,10% MFU requires a complete cycle below about758s. The historical
binary-reward GRPO cycle took about1460s and its900s window contained no complete
cycle. Its5.32% interpolated MFU is diagnostic context, not an accepted GSPO
baseline or proof of learning. The GSPO milestone above relies on the separate
closed sampled run, numerical admission and strict hardware-counter readout.
