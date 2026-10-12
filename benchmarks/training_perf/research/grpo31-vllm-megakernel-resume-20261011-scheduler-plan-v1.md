# Native 31B dispatch profiling and multi-GPU schedule

The prepared executable operation is a bounded CUDA-event observer inserted around
the actual installed V2 runner's existing model dispatch. It covers FULL graph,
PIECEWISE graph and eager branches through `kv_connector.finish_forward`, preserving
the complete branch source and `torch.inference_mode` decorator. It records at most
64 M1/M2 decode steps in 30 seconds, uses at most128 events, exports at most256KiB,
and performs no tensor copies, CUPTI capture, trace generation or weight staging.
Sampling, current-head validation, acknowledgment, tool calls and rewards remain
outside this interval; it is a native forward stream interval, not kernel
attribution or whole-cycle timing. Prefill and dummy/capture warmup are excluded.

`scheduler-prepare-v1.py --prepare` creates the exact private method source and
root-held operation packet. `scheduler-profile-v1.py` is physically default-off;
its `DecodeProfile` receives the actor's already imported CUDA module. At the
existing private runner installation seam, root compiles the generated method in
the installed module's globals and binds it **only to the owned runner instance**
with `types.MethodType`. The concrete `install_on_runner` helper performs these
steps after explicit root lifecycle admission and returns `(observer, restore)`.
Keep the original bound method for restoration. Attach
the explicitly enabled observer as `_grpo31_decode_profile`. Register each native
request only after the existing exact body/native-ID/rendered-token/current-policy
join, passing its original seed, prompt count/hash, output2048 and actual immutable
LoRA policy epoch. This is concrete instrumentation code; no actor is launched here.

At terminal request completion root joins the actor's native owned streams, then
calls `retire()`. It refuses unfinished events and does not block on GPU work.
Export the result using the existing owned exclusive-create lifecycle, remove the
observer and restore the bound method. Recording failures disable observation;
the original model call and its errors still proceed unchanged via `try/finally`.
The source tests cover default-off, dummy/prefill rejection,64/128 and30s bounds,
unfinished-event retirement, original seeds/epoch, context overflow and decorator
preservation. Source inversion restores the exact original dispatch region.

Root must first admit one original request pair on the already demonstrated M2
shared-KV path, task#6 `rich_3882`, seeds2026092900/1, original2048 cap. Continue the
original requests after profiling stops; do not force64 generated tokens or alter
stop reasons. K6 continuation uses remaining original seeds2026092902–05 in pairs.
The actual prior pair used2626 prompt tokens and produced281/230 tokens; the
15.29s host interval was instrumented and is not a baseline throughput result.
The existing4.5GiB pool has one4,831,313,920-byte shared backing with1843 blocks;
six overlaid descriptors are not six allocations. The pool does not establish
full32K M2 fit: source-native grouped TP1 M2 bound is8,750,366,720 bytes. Root must
retain the combined32K contract and compare short-request and capacity cohorts
separately. Actual occupancy, free blocks, graph workspace and peak memory remain
runtime witnesses.

## Candidate ordering and hardware allocation

1. TP1 native M2 plus existing graph dispatch on GPU0 is the smallest next screen.
   It reuses native resident W4 weights across two concurrently scheduled original
   requests without introducing communication. Compare existing graph mode and
   actor walltime with observer on/off; no graph gain is claimed by timed events.
2. TP2 on homogeneous SM120 GPUs0/1 is the first model-sharded candidate, subject
   to root ownership/leases and a separate native actor qualification. Full32K M2
   native grouped KV bound becomes4,375,183,360 bytes/rank. Keep block16,
   prefill1024 and sampler/LoRA/current-q semantics, then measure the complete
   actor. The current0/1 native primitive selected CUSTOM for rows1/2 and PyNccl
   for1024. Graph CUSTOM took12.720–14.416us versus PyNccl15.168–16.976us; eager
   selected CUSTOM45–47us was slower than PyNccl37–38us.120 same-shape graph
   reductions imply1.526–1.730ms of serialized primitive intervals, only a
   hypothetical floor component, not a prediction or measured actor reduction
   count. Native two-row reduction payload at hidden5376 BF16 is21,504 bytes;
   latency is decisive at decode, unlike prefill's11,010,048-byte1024-row tensor.
3. Native TP3 is **not runnable** by changing the CLI: installed Gemma4Attention
   requires query and KV head divisibility;32 query heads and16/4 KV heads do not
   divide by3. A custom uneven-head/packed-weight/LoRA partition is a new algorithm,
   not launch tuning. Three homogeneous SM120 GPUs0/1/5 can instead hold three
   independent TP1 actors with disjoint K6 pairs if measured model/KV fit and root
   resource authority permit, or a separately qualified PP3 pipeline. PP3 needs
   enough independent microbatches to fill its pipeline; M2 cannot saturate three
   stages. It trades per-layer collectives for boundary sends but adds bubbles.

GPUs2/3/4 are SM89/24GiB. Do not mix them into a latency-sensitive equal TP shard
unless a matched actor measurement justifies the slower rank and kernel variants.
Hardware has Gen4x16 host links, no NVLink, actual CUDA peer access1 and native peer
atomics0. The old static inventory's CNS/NS observation is historical; current
CUDA capability/primitive receipts take precedence. Peer access is permission,
not guaranteed bandwidth, and nativeatomics0 forbids an assumed remote atomic
work queue. Native tested CUSTOM/PyNccl transport remains the first implementation;
NCCL observed P2P/CUMEM is device tensor transport, distinct from bootstrap sockets.

## Exact fusion boundaries and lifetime rules

Installed Gemma4 call frames are input RMSNorm → packed QKV/LoRA → per-head Q/K/V
norms → RoPE → paged attention/KV update → O projection/reduction → post-attention
norm + residual → pre-FFN norm → packed gate/up → GELU/multiply → down
projection/reduction → post-FFN norm + residual → layer scalar. Graph these actual
frames with stable native row/position/slot metadata before introducing arithmetic
changes. Existing packed Marlin and compiler pointwise fusion must be measured;
Python call count is not kernel count. Fusion agent's independent local candidates
can target Q/K normalization+RoPE and residual/postnorm/pre-FFN boundaries.

For TP2, O/down reduction is a **fan-in barrier**. Never apply the following
nonlinear RMSNorm to a rank partial. A reduction+residual+norm candidate must first
make both partials visible, complete reduction exactly once and preserve native
BF16/FP32 casts, reduction order/tolerances and LoRA contribution placement.
Preserve native collective launch order identically on both ranks; no rank-local
conditional path may skip a collective. Capture native collective buffers through
the tested graph path; do not invent remote atomics or cross-device clock deltas.

Any custom persistent executor must use rank-local owned output tiles and native
event/stream or proven system-scope release/acquire visibility for readiness.
The key is `(policy_epoch, request_id, token_position, layer, phase, buffer_generation)`;
changing position, LoRA epoch or buffer generation invalidates readiness. A producer
cannot recycle QKV/reduction/KV scratch before every consumer finishes. KV slots
retain native block-table ownership and are retired only after native request
completion, prefix-cache references and all readers; graph replay cannot reuse a
stale slot pointer. EOS, tool/summary boundaries, sampler/RNG state and durable
acknowledgment remain in the original scheduler. Persistent loops must yield at
these boundaries and at cancellation; they cannot speculate extra original actions.

All active model/KV/LoRA buffers remain GPU-resident during acting. GPU weight
reuse is local to a rank/actor; sharing a model pointer across processes is not
implied. Do not overlap separate controlled TP1/TP2 comparisons or place a learner
on a leased actor card. Root controls the eventual actor teardown/resident learner
handoff and includes load/export/reload in whole-cycle accounting.

## Root-held resource packet

TP1 proposed GPU0 UUID `GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4`, total VRAM cap29GiB,
host64GiB,8CPU,600s startup plus original request deadline; observer allowance64MiB
incremental VRAM,128 event objects and256KiB export. Root enforces the actor bounds;
event count alone does not prove CUDA internal memory use. TP2 successor adds GPU1
UUID `GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67`, proposed24GiB/rank, separate authority.
GPU5 UUID `GPU-1738707b-dfa6-96df-839a-a291d4272011` is only a later independent
actor/pipeline proposal. GPU6 is excluded. Timeouts stop only the exact owned actor
cgroup; collection timeout alone must not truncate a request. Reuse retained
current-boot interpreter/library hashes with fresh bounded stats and owner joins;
no full framework hash or repeated global reference gate is added by this packet.

No runtime profiler, actor, CUDA operation, queue/AP action or lease change was
performed in preparation. Kernel attribution, TP2 actor fit/numerics, equal-quality
throughput, useful MFU, power and complete GRPO cycle improvement remain unearned.
