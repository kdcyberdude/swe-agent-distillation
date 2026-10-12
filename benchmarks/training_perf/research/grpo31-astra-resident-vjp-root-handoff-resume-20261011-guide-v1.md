# Native resident input VJP: root handoff

The independent operation source review passed with no source-signature blocker for the **synthetic operation screen**. It does not establish actual CUDA correctness, original-weight representation, full-policy gradients or training quality. The new controller is author-tested and needs root/independent review before runtime admission. No AP, worker permit, GPU lease or queue job was issued.

The held queue template is `preparation-v1.json` under this prefix. It runs the unchanged `grpo31-astra-native-cycle-resume-20261011-worker-v2.py` through the new default-off `controller-v1.py`; the original native-cycle files were not edited. The template fixes physicalGPU0/RTX5090, UUID `GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4`, one CPU/thread,4GiB host and4096MiB total device allowance,180s queue lifetime and2MiB output. Worker inner bound stays120s/2GiB additional allocation plus2GiB free device reserve. Root queue monitoring must enforce total process/device consumption outside PyTorch as well; the worker allocation counter does not establish that cap.

## Operation review

The installed `_custom_ops.gptq_marlin_repack` signature is `(b_q_weight,size_k,size_n,num_bits,is_a_8bit=False)`, with no permutation argument. The worker's original int32 packed `[N,K/8]` transposed contiguous to `[K/8,N]` matches the original native actor route. Eight4-bit nibbles occupy one signed int32; arithmetic right shift followed by `&15` recovers each nibble including the sign bit. Group32 scales `[N,K/32]` transpose before native scale permutation, and `scalar_types.uint4b8` has bias8. These conclusions are from current source and a small host integer check, not GPU execution.

`apply_gptq_marlin_linear(...input_dtype=torch.bfloat16,use_fp32_reduce=True)` bypasses its int8/FP8 input quantization branches. It calls native `ops.marlin_gemm`, unpads, and reshapes. The operation must actually return BF16 as the worker asserts; FP32 reduction does not make output FP32. N2048/K5376 and M1/2/6/64 are synthetic, not claims about original actor fused-QKV geometry. The no-atomic-add predicate remains an actual runtime gate.

The resident operation returns native forward unchanged and declares frozen-base input VJP `BF16(G @ W_eff)` with reduced-precision BF16 reduction disabled and no dW. That matches the original native actor's declared backward. It is not an assertion that finite-precision Marlin forward has this bitwise derivative. `W_eff=BF16((q-8)*represented_BF16_scale)` is independently reconstructed from the same generated integer/scales representation used for repacking. The forward numerical test resolves any discrepancy between that representation and actual Marlin dequantization. Dense GPU weight is retained outside saved-tensor offload hooks, with version and compute-stream checks. Those checks do not detect illicit unversioned external mutation; root must keep operands owned/immutable through backward.

The worker uses two FP32 reference reduction orders with TF32 disabled, finite/product-sum/reference-stability and relativeL2 gates declared before execution. These are operation screens, not whole-model gradient or training-quality acceptance. The existing CPU proof and this review do not replace the actual GPU run.

## Library provenance and remaining closure

Preparation read241,326B of named source/compact metadata with a32MiB reader cap; no library payload was read. It joins the existing `grpo31-native-TP2-peer-runtime-readout-resume-20261011-latency-root-library-authority-v1.json` (2677B) and that receipt's original interpreter and native-C identity references. Retained native-C hash is `7a283666e16f66348351ed0e877425016b09e1986a2a1086b0aaad08dbadd101`; source preparation does not hash the78MB library again. The lineage includes NCCL and driver descriptors, retained interpreter realpath/stat/hash and current boot.

This inherited authority explicitly says optional backend closure is unearned. Root must decide and approve the actual import/native-library route for this operation, not relabel a TP2 result as resident-VJP qualification. Runtime controller reads pinned metadata and checks current stat identities; it never rehashes large DSOs or interpreters. New content changes require root's existing content-authority workflow.

## Root AP and controller behavior

Root supplies one sealed AP with schema `grpo31_resident_vjp_controller_root_delegation_v1`; preparation enumerates its exact fields. It contains root authorization and synthetic-only booleans, current boot, bounded issue/expiry (<=600s), the fixed limits, exact queued UUID/CPU/output directory, exact source union including the controller's own hash, original interpreter path, and immutable `{path,bytes,sha256}` links for independent review, library authority, limits and delegated lease evidence. Root review must cover **all six source-map entries**, including this new controller. The operation-only review intentionally covers five existing provider sources and does not self-approve the controller.

Delegated lease metadata binds passed/current boot/physicalGPU0/exact UUID/one CPU/controller cgroup and expiry covering at least180s. Root, not this helper, earns those owner/lease/cgroup facts and enforces4GiB host/device bounds. Neither preparation nor controller queries/acquires a queue lease. Root checks actual resource availability and makes the held job eligible only outside six-GPU controlled comparisons.

After admission and source/library/metadata checks, the controller creates only its fresh AP-bound output directory. It generates the runtime-only worker permit using its actual PID/start/boot/cgroup, same child cgroup, exact UUID/CPU and fresh180s expiration. The child is started directly with the admitted interpreter and `--execute`, in its own process group. Parent160s monitoring captures at most512KiB combined log; the existing worker120s alarm remains. The controller checks child cgroup/group, enforces bounded metadata/output, stops the owned process group on timeout/failure and records `terminal.json`. SIGTERM/SIGINT enter cleanup; queue hard-kill or process death still requires root's outer process-tree cleanup and terminal evidence. GPU numerical pass is recorded only when the real worker result reports passed and actual_native_marlin and exits0.

Held command (AP/hash/output substitutions are root-only):

```sh
/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/grpo31-astra-resident-vjp-root-handoff-resume-20261011-controller-v1.py --execute --ap <ROOT_SEALED_AP_PATH> --ap-sha256 <ROOT_SEALED_AP_SHA256> --output <QUEUED_OUTPUT>/resident-vjp
```

No standalone root permit needs to guess a future controller PID. Queue starts the controller with its root-bound oneCPU affinity and exact CVD UUID; it creates the permit only then. Unresolved placeholders or missing independent controller review keep the template held. Do not run the original worker directly from the old template.

## Verification and decision

CPU45/math1/1GiB/120s proof passed13 negative metadata controls, physical default-off,16 signed-integer pack/inverse cases, RAM-only parent/cgroup/expiry assembly and actual cleanup of one owned CPU `/bin/sleep` process group. It imported no framework, issued no actual AP/worker permit, called no GPU/queue/lease API and did not simulate numerical GPU success. The new controller was never run with `--execute` in this preparation.

The next actual job resolves only whether the unchanged real native Marlin synthetic forward and resident input-VJP pass their declared reference gates. On failure, retain result/log/terminal and diagnose the first local error; do not widen tolerances or repeat blindly. On success, next work is original-weight inverse/export equivalence and same-input actual-projection numerical qualification before LoRA/attention/full-policy backward. Original task#6 rich_3882 K6 grading, objective/current-density/export/reload and quality gates remain necessary. No25% MFU or600s milestone is claimed.
