# Native FP32-output head passes actual-input operation gates

Both GPU diagnostics terminate0:101.867seconds on physicalGPU0/RTX5090 and
84.018seconds on physicalGPU2/RTX4090. The independent CPU audit terminates0
in13.842seconds after four CPU rejection-path controls passed. It verifies
62source pins perGPU, all18capture-off/on/off responses, unchanged nativeMTP2
runtime and APC, target/draft scope, input/checkpoint weight fingerprints,
all vocabulary columns, numerical errors/outliers, dtype restoration and memory.

For each architecture, three fixed label-blind actual BF16hidden rows and the
unchanged tied BF16embedding are tested separately atM1 and joined atM3. A
separately blocked4096-column FP64CPU product matches the worker's full FP64
projection and softcap references exactly on all3x262144coordinates. Across
both architectures/layouts, worst normalized FP32 projection maximum/RMS errors
are2.252e-6/1.161e-6, and softcap maximum/RMS errors1.811e-6/9.959e-7.
The original2^-16maximum/2^-18RMS limits and no-worse-than-both-native controls
pass unchanged. Maximum extra allocated GPU memory is279314432bytes, including
the256MiB timing eviction buffer, below the original512MiBbound.

All capture-off/on/off tokens are neutral. Native BF16before/after replays match
exactly. EachM1native replay matches its captured logit vector, while theM3native
replay does not match the correspondingM1capture on either architecture. This
is a batch-shape diagnostic, not proof that head rounding caused the full
quality regression or that FP32head resolves all batch dependence.

FP32-output operation medians are slightly slower: roughly0.536-0.541ms warm
and0.558-0.559ms evicted forM1 on5090, versus0.532-0.534/0.552-0.553ms BF16;
on4090,0.898-0.910/0.926-0.927ms versus0.895-0.898/0.919-0.920ms. This is a
numerical-fidelity candidate. No end-to-end speedup is established.

The first independent audit758failed before tensor loading because Docker
saved ten safetensors files root-owned0600. A GPU-free repair changed only
those files' ownership, with exact hashes before/after; the unchanged audit760
then passed. Its original failure and the first Docker-CLI virtual-address-limit
failure remain retained. Neither tensor bytes nor numerical bars changed.

All captured inputs, FP64references, native/FP32outputs, raw step ledgers,
responses, runtime/source snapshots, failures and controls are retained. Raw
model/input evidence totals350925457bytes before queue/source evidence; large
ledgers use byte-reconstructed64MiBparts. Model weights and caches stay excluded.
Generation precision stayed BF16 throughout these diagnostics. A prospective
serving candidate still needs its matching nativeMTP2 joint/runtime witness,
original frozen1501benchmark qualification at1088/115/18floors, and fresh
performance/energy/bandwidth evidence. The >50%goal remains active.
