# Original Gemma31B QAT CPU handoff

Ten stdlib tests pass for code owned under `mpk_staging/qat/`. Actual original
checkpoint JSON headers, native compressed-tensors/Marlin source and retained
numerical failures were read. No model tensor payload, Torch, CUDA, GPU query,
Docker, compiler, inference or profiler was used.

`representation.py` implements executable exact checkpoint bit contracts:
signed quantized values[-8,7] are stored unsigned with offset8, eight nibbles
little-endian along K in signed I32 storage. They are **not two's-complement
nibbles**: all packed zero bits decode to eight -8s, `0x88888888` to eight0s,
`0xffffffff` to eight7s. Every value/position is tested. Scale lookup switches
at each32 K values and retains original BF16 bit patterns. Small CPU oracle
dot products explicitly separate FP64 represented-weight reference from the
BF16-rounded-dequant reference; neither becomes serving arithmetic.

Native compressed-tensors WNA16 chooses `scalar_types.uint4b8`, not arbitrary
int4. Native Marlin then permutes weight layout, calls `gptq_marlin_repack`,
transposes scales from[N,G]to[G,N] and permutes grouped64-entry blocks. The CPU
scale helper matches AST-executed actual native `get_scale_perms` without
importing Torch, changes no scale bits, and rejects the distinct single-group
permutation branch. It does **not** implement Marlin weight repacking. Decoding
native Marlin-repacked words as raw checkpoint words is rejected. Exact raw
packing/scale agreement does not prove native GEMM arithmetic equivalence.

`inspect_headers.py` reads only safetensors JSON header bytes, validates actual
layers0/15/35/55 original down-projection metadata and hashes native sources.
`original_header_native_task_contract_v1.json` binds original I32[5376,2688]
packed weights and BF16[5376,672] scales, hidden5376/intermediate21504/60layers,
static symmetric group32 and unchanged native failure records. Header hashes
are metadata provenance, not full checkpoint byte audits; existing valid
original-weight audits remain necessary and reusable.

`tasks.py` defines a concrete three-input/one-output original-checkpoint ABI:
activationBF16[M,K], packedI32[N,K/8], scaleBF16[N,K/32] → outputBF16[M,N],
namespace `gemma31b.original-qat-group32/v1`, device task name
`gemma31b_original_qat_group32_v1`. Coordinator reserved device TaskType126;
this is separate from benchmark task IDs and is explicitly **not registered**.
SM89 andSM120 are separate target declarations. Graph submission fails before
GPU work if the dedicated task is absent. A protocol fixture verifies exact
buffer objects survive registration; it does not emulate GPU execution.

Exact missing-op reproduction: `test_pinned_registry_reproduces_missing_task_before_GPU`
reads pinned `mirage/src/kernel/task_register.cc`; the dedicated packed task is
absent, while line876 `register_linear_task` emits the generic
`kernel::linear_kernel<bfloat16,...>` at line908. That generic two-input dense
task has no original I32/group32/BF16-scale input ABI. It cannot establish this
task by architecture-flag changes. Native required loader source is
`vllm/.../compressed_tensors_wNa16.py:34–40,156–170,231–239`, native Marlin
`kernels/linear/mixed_precision/marlin.py:76–180,192–219`, and scale/FP32-reduce
logic `quantization/utils/marlin_utils.py:447–468,685–746`. Exact hashes are in
the retained JSON proof. Host-source hashes still need image binding at GPU
admission if not covered by an existing native source audit.

Original failures remain binding: the retained layer35 nearest BF16
representation floor is .1154993896 against unchanged .1 maxAbs/referenceRMS.
Native TP2 fails before the experimental full-input partition; that branch
never executed. No tolerance adjustment, new precision, dense replacement or
expensive unchanged retry is justified by the CPU packing tests. Existing
native full1501 and600-second B1 baseline remain valid separate evidence.

Smallest actual next lowering question: can a dedicated Task126 execute **two
real original M1×N64×K128 projection tiles** persistently on each architecture,
using retained layer15 M1 activation slices and four original group32 scales,
while matching native local dequant/cast/FP32-reduction staging and unchanged
native/FP64 gates, with a GPU trace proving scheduler/task execution? Each tile
requires only4KiB packed weights,512B scales and256B activations. A bounded CPU
export slot must first bind tiny original tensor slices, native CUDA Marlin
device arithmetic and actual task source; no whole weights need loading.
Adapting a host `ops.marlin_gemm` launch inside a persistent worker is not a
device task implementation. Native Marlin workspace/barriers/split-K ownership
must be reconciled in a cooperative device callable, not silently omitted.

**No GPU request yet:** no original-QAT device lowering has compiled. Submit
immutable device source, input provenance, CPU compilation, exact UUID/resource
command/timeout and fixed numerical/trace gates before coordinator admission.
On unsupported/incorrect/slower: retain failure, no performance promotion.
On representative task success: only persistent subgraph evidence; complete
31B decoding, model functional qualification and600-second matched comparison
remain outstanding. No persistent decoder or vLLM integration is delivered here.
