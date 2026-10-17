# Small SFT notebook comparison

The user selected the official Gemma4 E2B **text SFT notebook dataset**, then
limited this first comparison to **900 training seconds per arm**. Do not
automatically extend this study to two hours. The official source is pinned at
[Unsloth notebooks revision26a6181](https://github.com/unslothai/notebooks/blob/26a618143bb36ecb36050b1bcb38b602b64a2ee5/nb/Gemma4_(E2B)-Text.ipynb),
SHA256 `20f6c91aca129f51a0d82495741276375c455e38457c2b3caf63b67d5cbee69c`.

Preserve its BF16 E2B weights, first3000 `mlabonne/FineTome-100k` conversations,
gemma-4 template, response-only masks, text attention/MLP rank8 alpha8 adapters,
batch1 with four accumulation steps, AdamW8bit, LR2e-4, weight decay.001,
seed3407 and five warmup updates. The installed Trainer's actual truncation
limit and masks are recorded rather than inferred from the model capacity.
The duration adaptation extends the60-update linear horizon to10000 in both
900s arms; the three-update loader/finite screens retain the literal60-step
schedule. Neither arm may continue with a zero learning rate after60 steps.

Both arms use physicalGPU1, the same initial adapter bytes, runtime, shuffled
input/mask stream, optimizer and objective. GPUs0–5 are exclusively reserved
for the controlled comparison; GPU6 is excluded. Active-card and full-reservation
MFU use209.5 and1124.1 nominal dense BF16TF/s respectively. These denominators
must remain separate. Six reserved cards do not mean six cards train this
single-GPU default notebook.

The candidate ports the native-primal global BMM attention backward, local
FlashAttention, and seven selective global-attention caches from the qualified
small-SFT implementation. It retains the notebook's Unsloth norms, loss,
trainable MLP adapters and Adam8bit lifecycle. The earlier frozen-MLP chunk
shortcut does not apply to trainable notebook MLP adapters. No transfer of the
32K rank32 performance or quality qualification is claimed. The old native
SDPA baseline must never be labeled an Unsloth baseline.

Use `campaign.py` for the quiet local successor chain. It admits a real
Unsloth three-update screen, a matched candidate screen with retained actual
attention operands/upstream, and a same-represented-input tiled FP32
forward/VJP oracle before the two900s arms. Policy is1% forward/2% VJP relative
L2,10%/20% peak-normalized error, and finite values. CPU reference tests also
check against FP64 autograd. A failed screen stops the chain with retained
receipts and logs; investigate the first failure before a new version. The
cost bound is1800 inclusive seconds per screen/oracle and2700 per900s arm,
including loading, compilation and evaluation. Only the15-minute training
windows are requested; these larger hard limits bound setup and failure.

The fixed32-conversation monitor is evaluated at initial state, the first
completed update after600s, and after900s. Final qualification uses256 additional
deduplicated FineTome conversations after index3000. Both arms use the original
Unsloth evaluator with candidate attention disabled. Record actual boundary
lag. Evaluation preserves all RNG state and is excluded from training seconds;
loading, export and evaluation remain inside whole-worker board energy. The
candidate also scores at the baseline's terminal update when it reaches that
update within its own900s. Final paired-conversation noninferiority has a
prospective.01nats/token margin and10000 bootstrap draws. Both monitor losses
must improve and both arms must make genuine learner updates. One training
seed and a15-minute trajectory constitute a pilot, not broad equivalence.

Report raw Trainer CE objectives and common held-out token CE against training
time, optimizer updates, input/supervised tokens and examples. MFU credits only
algorithmic useful matrix work; padding, checkpoint replay, unnecessary frozen
weight/input gradients and scalar work receive no credit. Whole-step timing
encloses completed useful work; minute boundary bounds include complete or
possibly overlapping updates without interpolating partial work. Compilation,
communication and inter-update waits remain included in training time.

Hardware bandwidth comes from actual five-column CUPTI PM byte counters,
including DRAM read/write/total and PCIe read/write, rotated while the learner
pauses for evaluation. Reject lost samples, mutable final images, gaps or
clock/coverage failures. Bandwidth bounds include certainly contained and
possibly overlapping boundary samples; do not substitute memory-busy percentages
or NVML sampled PCIe rates. Device-wide counters include display/driver activity.
NVML power is sampled every200ms and cumulative-energy queries retain explicit
before/after host brackets. Preserve active and six-board energy separately;
CPU/RAM/PSU energy and queue wait are outside this measurement.

All outputs, downloaded notebook/license, source snapshots, failures, datasets,
checkpoints, telemetry, caches, JSON/CSV and scientific PNG/SVG/PDF figures remain
under `/alex/gemma_swe_artifacts/small_sft_convergence_20261014` (the FineTome
parquet and unchanged model bytes are referenced read-only from existingAlex
caches). `readout.py` rejects failed/short stages or mismatched recipes rather
than inventing curves. `campaign.json` records local progress without GPU
telemetry notifications. No current notebook speedup or convergence result is
claimed until closed receipts and readout exist.

CPU checks:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
UV_CACHE_DIR=/alex/gemma_swe_artifacts/small_sft_convergence_20261014/cache/uv \
uv run --no-project --python benchmarks/.venv/bin/python --with pytest \
python -B -m pytest -q -p no:cacheprovider benchmarks/training_perf/test_small_sft_convergence.py
```
