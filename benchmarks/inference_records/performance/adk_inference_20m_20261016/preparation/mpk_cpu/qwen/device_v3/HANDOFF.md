# Exact native Qwen GDN device callback: CPU build

Actual native source is pinned to vLLM commit
ced6857afa0ea7b2e3f0846a62e1394e90f15607,
`csrc/libtorch_stable/gdn/fused_gdn_decode_kernel.cu`, SHA
9581d256847b1922b21a54c39086d92da4f402b7310b0e8649e45ec0cae341fe.
The generated callback retains the actual native nonlinearities, FP32 state
decay/dot/update, lane XOR reduction order, accepted-count-minus-one state
selection, per-token state stores, BF16 core-output rounding, gated norm and
BF16 final output. It does not substitute a generic recurrent model or MTP path.

Native kernel uses256threads/eightwarps/chunkV32/fourvalue rows perwarp.
Simply setting128threads makes eight rows perwarp while hardcoded reduction
arrays still contain four entries. The generated128thread callback uses
chunkV16/eightchunks to retain exactly four value rows perwarp. Whole native
token warps are scheduled as t=warp;t<num_tokens;t+=4, including all five
MTP4 target-query tokens. Only thread/chunk assignment and explicit request/
value-head arguments change; original floating expressions remain source-exact.
Five stdlib mapping/source tests pass. No test claims CUDA numerical equivalence.

Actual callback compiles forSM89 andSM120, forced FP32 StateT, H16/HV48/GQA3,
native SiLU output variant, five state columns. CPU compile receipts report
48registers, onebarrier, zero stack/spills and **28,736B static shared memory**
on both architectures. Commands are sequential core31/thread1/<=2GiB/30s per
target; actual durations1.10/1.02s. No Torch import, GPU initialization or launch.

Task129 is reserved but **not registered or executed**. The full generated
persistent worker's static+dynamic shared memory and occupancy must be measured
before launch. Existing96KiB dynamic allocation cannot coexist with28,736B
callback static memory under a99KiB block limit. A next candidate can carve
identical aligned arrays from the persistent per-worker extern-shared scratch,
preserving every expression/barrier and compile-time bounds. Do not merely lower
the runtime allocation when other tasks assume the compile-time maximum.

No real actual-MTP5 post-convolution input has been bound yet. Existing retained
GDN36 captures are prefill, with `_forward_core` arguments captured **before
convolution**. They cannot establish that this post-conv native decode callback
was tested. A new separately prepared observer under `qwen/device_v4_observer/`
targets the existing native `_forward_core_decode_spec_post_conv_fused_norm`
operation and records actual post-conv tensors, original constants, accepted
count/slot metadata, selected FP32 state before/after, and native output.
That observer is unadmitted and never imported/run here.

Preserve original FP8 weights/block128scales, FP32 recurrent state, BF16 KV,
xhigh/MTP4 trained drafting/native target verification, seeds42/43 and natural
remaining32K caps. Callback/source/CPU compilation are not model decoding,
functional quality, a persistent runtime trace or a performance result. No GPU
request is ready until actual-input closure, registry/ownership and full-worker
resource gates plus original native/FP64 numerical gates are concretely ready.
