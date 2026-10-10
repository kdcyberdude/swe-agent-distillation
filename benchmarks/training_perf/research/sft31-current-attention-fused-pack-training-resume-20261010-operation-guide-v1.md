This append-only packet prepares four held screens: local/global on physical
GPU0 (SM120 UUID c919cc4d…) and GPU3 (SM89 UUID 7e8e4db9…); the full exact UUIDs are
in each inherited protected prepare JSON. It does not admit, enqueue or execute
GPU work. The core/48-check receipt remains frozen. The new wrappers have a
whole-source inverse to the earned fused-dS V2 rendered operation runners.

The explicit generic window bindings are local=1024 and global=None. Both use
the original represented T1924/Q32 inputs, corresponding KV16/D256 or KV4/D512,
and the same incoming gradients, captured mask/scalars and independent FP32
references. Original precision tolerances, exact-zero screens, significant
outlier reporting and repeat checks remain unchanged. Old native absolute
accuracy holds are retained as separate evidence. No native/reference rerun,
FP64 contraction, held-out NLL or learner update is introduced.

The private factory wraps the new core's lazy kernel with the unchanged actual
`TrackedKernel`, runs its unchanged 182-element same-object high/residual parity
prelude, and then supplies that same guard to the generic core. The prelude must
pass before either full operation; its one tiny specialization receives no full
operation credit. The original unprofiled operation and profiled repeat remain
the only two full operations. Actual required counts are:

| Scope | BF16 mm/FP32 outputs | Forward/backward mm | Fused launches | JIT |
|---|---:|---:|---:|---|
| local | 960 | 192/768 | 64 | micro1 + operation64; 3 specializations |
| global | 624 | 48/576 | 16 | micro1 + operation16; 3 specializations |

Pack ledgers remain separate and match the old fused V2 expected dictionaries.
The new fill ledger must be exactly entries4/completed4/restored4, incoming equal
to the actual initial fill value four times, and no secondary errors. The actual
Scope reports its initial/final fill value and records owner restoration errors.
The inherited EF cleanup seam independently attempts final fill restoration and
requires it alongside the existing strict flags and allocator cleanup gates.
False5 remains outside each manual region, with DetTrue/warnFalse and all three
reduction flags false inside. Prelaunch `CUBLAS_WORKSPACE_CONFIG=:4096:8` and
owned `TRITON_CACHE_DIR` are unchanged. The queue controller sets the cache before
importing the worker or frameworks. There is no silent native/eager fallback.

Protected held preparations are named
`operation-{local,global}-prepare-runner-gpu{0,3}-v1.json`; future root APs are
`operation-{local,global}-admitted-runner-gpu{0,3}-v1.json` in this prefix. New jobs
are `sft31_current_attention_generic_fused_pack_{local,global}_resume_20261010_gpu{0,3}_v1`.
The unchanged queue controller reads the new pinned `worker_source`; root owns
review, source/payload cost admission, actual worker.admission, queue validation,
leases, APs and MFs. Each preparation retains the old source map, adds all new
imported source/dependencies and pins the exact old preparation as lineage.
The source proof receipt is a separate prerequisite; it is not a GPU admission.

Original bounds remain 60s worker /75s whole queue, one CPU/math thread,
4GiB host, 3GiB live allocator, 4GiB incremental board, 16MiB per artifact,
64MiB total artifacts/cache, at most three JIT specializations, and no tensor
exports. Compilation/setup and the parity prelude stay outside second-operation
profile timing, but inside whole-worker cost. Actual runtime fixture/reference
loads and any root payload hashing retain the existing declared costs; source
preparation performed zero payload, raw-trace or reference reads. Fresh-source
and reference integrity must be admitted separately, not called zero-cost.

The targeted source proof executed the actual new private factory, generic FW
and VJP, manual Scope/finish and runtime guard for both card descriptors and
incoming fill=True/False (eight source cases). It checked compiled controller
callback/global identity, exact whole inverse, window signatures, ledger
counts, three specialization metadata and default-off AP/prepare namespaces.
The 182-element body/old controller failure receipts are reused, not replayed.
CUDA API, compiler PTX, actual kernel parity, numerical distributions, allocator
fit and timings remain held. Descriptor/kernel/IO stand-ins are explicitly
identified in the new receipt.

Preparation command (append-only, will reject existing outputs):

```
timeout 120s taskset -c 44 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-attention-fused-pack-training-resume-20261010-operation-prepare-v1.py
```

This T1924 operation screen cannot establish all variable-T CUDA cases, complete
learner quality, a controlled speed gain, 600s MFU or a hardware ceiling. Root
must review actual numerical screens before enabling the arithmetic-changing
core in the learner.
