# Task126 real registration and representative-screen handoff

Inputs/code from sealed device_v2 are reused without recompilation: the actual
packed-QAT device callback compiled onSM89 andSM120 (44 registers, no spills or
barriers). Tiny CPU export v3 completed in.965s with564,768,768B peak aggregate
RSS/core31/threads1/CUDA tripwire. It reads only9,216 original packed/scale bytes
and256 activation bytes, preserves exact original byte ranges/hashes, source
file identity and sealed header/full retained input capture SHA. It neither
loads full weights nor computes/claims a whole23GB checkpoint SHA.

Independent stdlib byte-range/F64 audit now closes both original tiles. Nearest
BF16 representation floors are.00751337 and.00667150 against unchanged.1.
Those are feasibility diagnostics; no native/candidate GPU numerical test ran.
The separate full-layer35 floor.115499 remains binding.

`task126.patch` is a real private-source integration patch, never applied to
live checkout sources. `git apply --check` passes against the pinned working
base; `patch_manifest_v2.json` binds base paths and patch bytes. It adds:

- Device TaskType126, dedicated C++ shape/dtype/stride/alias/128thread guards,
  variant registration and graph dispatch for three inputs/one output.
- Python `gemma31b_original_qat_tile_layer`, strict original checkpoint-layout
  BF16[1,128]/I32[64,16]/BF16[64,4]→BF16[1,64] builder onSM89/SM120.
- Exact compiled device callback/native helper headers (only callback relative
  include path is rebased), and persistent profiler name for Task126.
- Runtime compiler Torch header-only include path and removal of inherited
  `-use_fast_math` **only when this QAT task is used**. Native BF16 conversions,
  group scale multiply and explicit BF16/FP32 MMA remain as compiled v2.

The first generated patch had an EOF formatting failure because an upstream
header lacks a terminal newline. Its exact patch and generator are retained.
The corrected generator preserves native EOF bytes with the standard git
`No newline at end of file` marker; no arithmetic source changed.

`bind_graph.py` attaches actual caller-owned tiny CUDA tensors through real
MPK `attach_input` then registers two original tile tasks. It creates no runtime
or launch itself. `native_control.py` implements the real native API sequence:
rawCT[N,K/8] transpose/contiguous; `ops.gptq_marlin_repack` with K128/N64/bits4/
is_a_8bitFalse; original scales transpose/contiguous then native group32
`marlin_permute_scales`; native workspace/empty ZP; `apply_gptq_marlin_linear`
with uint4b8, original BF16 input, input_dtypeNone, input_global_scaleNone and
use_fp32_reduceTrue. K128 forces native atomic-reduction selection false.

`admitted_screen.py` provides an executable **unadmitted** coordinator-only
screen. It requires exact queue-label/CUDA UUID environment and immutable pins
for every factory/code/reference/input blob before importing Torch/vLLM. Actual
device UUID/architecture is checked only inside that admitted GPU executable.
Sequence: native-before numerical gate; actual profiling-enabled MPK ONEPASS
runtime from a pinned coordinator factory; bind both tasks; compile; one actual
launch; candidate FP64 gate; exactly two positive-duration paired Task126 CSV
events; native-after; exact BF16 bits across all three phases. Partial outputs
are retained and actual runtime finalized on failure. There is no fallback
executor or fake numerical result. Five stdlib CPU tests cover actual builder,
buffer bindings, native API kwargs, alias/layout rejection, numerical and trace
guards. Protocol fixtures are labeled CPU-only and establish no GPU behavior.

**Remaining before GPU admission:** primary must apply/rebase this patch into a
new versioned private staging snapshot, build its actual host extension and
compile the registered graph. The shared pinned ONEPASS runtime's currently
reported missing `prepare_next_batch`/`prompt_length` code path also blocks a
real launch and is assigned to the hardware agent. Supply a pinned factory
returning an uncompiled actual `mirage.mpk.persistent_kernel.PersistentKernel`
in ONEPASS mode with a private profiling buffer/trace stem, conservatively one
worker/four schedulers and valid native metadata. Do not route around the
scheduler with the standalone compile harness. Runtime occupancy/shared memory
and task progress must be established in the admitted trace.

Then prepare two separately bounded GPU numerical/trace screens, physical2
SM89 UUIDGPU-ef79a5da-b848-4f9d-0757-fef2c475b445 and physical0 SM120
UUIDGPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4; GPU6 excluded. Proposed worker
command is `uv run --no-project --python benchmarks/.venv/bin/python python
.../device_v4/admitted_screen.py --spec <sealed-per-target-spec> --output
<new-artifact-dir>`. Primary must complete the exact source/factory spec and
queue CPU/RAM/time limits before admission (suggest4CPU/8GiB/180s each, no
performance claim). On native gate failure stop before candidate launch; on
candidate numerical/bit/trace failure retain evidence and reject; on pass only
representative **partial-projection persistent subgraph** evidence is established.
No fullQAT projection, model decoding, quality, vLLM integration, MFU or600second
matched speed comparison is claimed. No GPU experiment has been started here.
