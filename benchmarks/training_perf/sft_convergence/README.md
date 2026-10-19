# Default Kaggle 31B SFT comparison

The current authorized study is **15 minutes of active training per arm**.
Stop after the closed comparison for user review; a two-hour successor is not
currently authorized. Retain the shared10000-step schedule so this duration
screen changes neither arm's learning-rate trajectory. Monitor held-out CE at
start,10min and the15min endpoint, and score256 separate final conversations.
The previous uncapped balanced run failed on a6578-token training example after
50min; retain its failure/checkpoints. This15min screen keeps stock balanced
placement and the same full training corpus/order. The8GiB-cap proposal was
rejected by a CPU meta-model check because it spills layers to CPU; both own
capacity jobs were superseded before launch with their source bytes retained.
Qualify the candidate's longest training examples with three real updates first.
The original baseline long-context memory failure remains unresolved and must
be fixed and disclosed before any later two-hour study. No examples, response
masks or notebook model bytes are removed from either arm.

Both arms record every training loss and actual example/input/response-token
count. Rotating20ms single-pass CUPTI collectors measure DRAM and PCIe bytes
on all six leased devices during learner intervals. Collectors rotate only while
the learner is paused at checkpoint boundaries; retain raw five-counter ledgers,
clock anchors, stopped counter images and finalization evidence. Minute plots
use contained/intersecting interval bounds; missing coverage stays unknown.
MFU is a declared algorithmic useful-matrix FLOP estimate from the actual410
rank8 projection pairs, causal/window attention and response head. It excludes
replay and uses all six reserved cards'1124.1TFLOP/s dense BF16 reference. Do not
present GPU busy percentages or this estimate as measured hardware FLOP counts.
Mean power comes from cumulative board-energy bounds over the same minute
intervals; retain sampled power/PCIe telemetry and whole-worker board energy too.
Graphs cover SFT only, with separate loss-vs-time and loss-vs-update views.

The user selected [Gemma4-31B-Unsloth](https://www.kaggle.com/code/danielhanchen/gemma4-31b-unsloth).
Its matching Kaggle source is pinned at Unsloth notebooks revision
`26a618143bb36ecb36050b1bcb38b602b64a2ee5`, SHA256
`679eb6960c7c755f082237b65c71dfcf1f5110f4b8e68b709f1dc55cece1b8a1`.
Retain the notebook/license, NF4 checkpoint, dataset, runtime and source hashes
under `/alex/gemma_swe_artifacts/convergence_study_20261014`.

Use balanced model sharding across physical GPUs0–5, with the notebook's
global batch4, rank8/alpha8 attention/MLP adapters, first3000 FineTome examples,
thinking template, response-only masks, Adam8bit, LR2e-4, weight decay.001,
seed3407 and five learning-rate warmup steps. GPU6 is excluded.
Record the actual installed Trainer defaults, especially its truncation limit:
the model's8192-token capacity is not a claim of useful8192-token training.
The installed balanced planner omits `model.vision_tower.std_bias/std_scale`.
An isolated dispatch adapter supplies their parent-module entry on the already
planned vision device, preserving every original child placement and tensor value. Other
missing tensors fail. Retain this loader compatibility change in both arms.

The literal pilot retains60 steps. To support two hours of training, both arms
share a10000-step linear schedule, chosen before timing/quality results.
This horizon extension is the declared recipe change. One-hour stages fit the
local queue's7200s inclusive bound and resume adapter/Adam/scheduler/Trainer/RNG.
Check full state at training start. Checkpoints/evaluations occur at completed
optimizer boundaries every600 training seconds; report the actual boundary lag.
Evaluation/export pauses are excluded from training seconds and retained in
whole-job time and six-board energy. Initial compilation in training is included.
The candidate also exports/scores the baseline's terminal optimizer update,
so time and board energy to equivalent update count and held-out quality are
measured directly. NVML cumulative-counter bounds cover the full training
worker, including model/framework loading and evaluation/export; queue wait,
Docker creation and CPU/RAM/PSU energy are outside those board-energy bounds.

Common held-out response NLL uses deduplicated FineTome conversations after
index3000, fixed before training. Use32 examples periodically and256 for final
qualification on256 additional conversations, with identical token IDs/response
masks and the original scorer. The final256 are disjoint from the32 monitor
conversations used for periodic divergence checks.
Report quality against time, updates and supervised tokens. Treat gradient
norms as diagnostics. The prospective one-sided noninferiority margin is.01 NLL;
bootstrap complete conversations. One training seed provides a pilot trajectory,
not broad seed-level equivalence. Divergence requires investigation and repair.
Both monitor trajectories must improve from their common initial NLL, and
both arms must make genuine new-gradient parameter updates. A failed gate
is retained and cannot be relabeled as qualified convergence.

The original20.57% natural32K MFU candidate uses a different QAT W4A16 checkpoint
and q/v rank32 topology. It cannot be relabeled as this default NF4 notebook.
The notebook comparison must retain NF4 checkpoint bytes and adapter inventory
when porting the optimization. No convergence or speedup is claimed before
closed matched runs and held-out readouts.

The first matching NF4 port preserves the notebook runtime and applies the
same15 saved-layer selection as the QAT candidate for sequences≤1024 tokens,
avoiding their checkpoint replay; longer sequences keep stock checkpointing.
The uncapped measured default map assigns unused vision to5090 GPUs0/1,
while text occupies4090 GPUs2–4 and5090 GPU5. The candidate places20 text
layers each on5090 GPUs0/1/5, puts the tied embedding/head onGPU0 and retains
unused vision onGPU2. Both arms reserve the same six cards, and all six board
energy counters remain included; only three cards compute text in the candidate.
Its NF4 projections, norms, LoRA and loss remain unchanged. This does
not port QAT-specific grouped Marlin projection reuse or establish that the
earlier20% MFU transfers to short FineTome sequences. Measure this port before
making any notebook speedup claim.

CPU checks:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest benchmarks/training_perf/test_sft_convergence.py
```
