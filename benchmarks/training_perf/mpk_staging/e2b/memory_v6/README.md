# ONEPASS generated scratch ownership, v6

This patch fixes the generated allocation lifetime, not model arithmetic.
It is prepared against source-pinned stagev3 bytes without editing that stage.
CPU source/lifecycle checks pass; C++ compilation and GPU allocation/cleanup
execution remain pending primary admission.

`src/kernel/runtime.cc` emits local cudaMalloc buffers for CUDAMallocTensor and
ShuffledTorchTensor but loses their addresses after initialization. Existing
finalize frees runtime queues, tasks, events and streams, not those buffers.
E2B's current projected produced scratch is6,545,920bytes per graph; repeated
one-graph-per-request compilation therefore accumulates CUDA allocations.

The patch registers only these two generated CUDA allocation kinds in a
module-local pointer vector under MODE_ONEPASS. TorchTensor/FusedTorchTensor
are externally owned and are never registered; native model weights, KV,
controls and logits remain owned by their original tensors. NVSHMEM allocations
are untouched and are not passed to cudaFree.

ONEPASS finalization first nonblockingly queries both private worker and
scheduler streams. Outstanding work or an asynchronous CUDA error returns to
Python before freeing anything. The caller must explicitly finish work then
retry. Nonsplit launch already synchronizes the device before returning.
Completed finalization cudaFrees owned pointers, popping each only on success,
then performs the existing runtime-resource cleanup. A failed free keeps that
pointer registered and leaves Python's finalized flag false. Successful
finalization prevents subsequent Python launch. External tensor references are
retained; no external free or ownership transfer is introduced.

This is scoped to sequential per-module ONEPASS lifecycle. The existing
module-global RuntimeConfig architecture is unchanged; concurrent independent
instances sharing one loaded generated module are not newly supported.
Existing unrelated runtime cleanup error handling is not redesigned.

Apply only in a new versioned staging source:

    git -C STAGE apply --check /absolute/path/onepass_scratch_ownership.patch
    git -C STAGE apply /absolute/path/onepass_scratch_ownership.patch

Rebuild src/kernel/runtime.cc and the extension, regenerate actual attached-input
model/operation code, then recompile the generated CUDA extension. Old generated
code lacks allocation registration; pairing it with only the new header does
NOT fix leaks. Use an immutable coherent source/generated module snapshot.

CPU verification (no Torch/CUDA import):

    PYTHONDONTWRITEBYTECODE=1 taskset -c31 benchmarks/.venv/bin/python -B \
      benchmarks/training_perf/mpk_staging/e2b/memory_v6/test_ownership.py

Passed four checks: exact owned allocation kinds; query-before-free ordering and
failed-pointer retention; actual AST-extracted Python finalize retry/reference
lifetime; C-wrapper error propagation and finalized launch rejection. Clean
patch-apply check also passed. These are source/lifecycle tests, not a GPU leak
measurement or inference evidence.

Next admitted GPU correctness check should reuse original captured tensors and
one bounded operation/model runtime: launch; attempt immediate finalize while
work is demonstrably outstanding and require no frees + RuntimeError; complete
work; finalize; repeat on a fresh runtime. Retain CUDA allocation/free events
and match generated allocation addresses to exactly one free per pointer while
confirming all externally bound tensors remain valid. Separate CUDA-module and
Torch allocator caches from owned scratch; raw free-VRAM drift alone is not a
precise pointer-ownership proof. Reject any missing/double/external free,
forward-progress error, output change, or failure to reject outstanding work.
Full quality and exactly600s performance gates remain unchanged.
