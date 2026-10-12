# GPU setup comparison

The benchmark binds the six project cards to UUIDs: physical GPUs 0, 1, 2,
3, 4, 5. GPU 6 runs ComfyUI and is excluded. GPU 5 drives the desktop;
its telemetry and potential display contention remain in the results.

The completed stock595/stock615 measurements and published hardware comparisons
are in [baseline_reference.md](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/gpu_setup/baseline_reference.md).

The current [bottleneck diagnosis](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/gpu_setup/bottleneck_diagnosis.md)
distinguishes peer collectives from CPU weight/activation offload. The four-stream
driver controls are complete. The fresh full replay of the existing qualified
eight-stream/`cudaMallocAsync` recipe with SYS routing completed in
`patched615_pt_current_eight_sys`: 401.06 tokens/s, 11.2% above the earlier
four-stream SYS run, with original exact gradients and matching adapter,
optimizer/RNG and frozen state. The sequential recipe comparison is not an
isolated driver result. The requested actual CURRENT deep profile also
completed with all original exact-gradient/state gates passed. Stock
restoration and the short stock SYS return control also completed. The
return passed 3,024 integer-exact checks and used SHM in both settings; the
fork's SYS/P2P large-buffer collectives remain 2.44–4.89× faster.
[Completed return control](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/gpu_setup/stock615_pt_nccl_sys_return/return-control-summary.md).
The user subsequently reapplied the pinned fork and rebooted. The final
loaded-module/library/identity-domain checks passed; the final alternating
control passed 3,024 checks with P2P/CUMEM enabled and SHM when disabled.
The host now runs the verified P2P fork.
[Final boot and transfer verification](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/gpu_setup/patched615_pt_nccl_sys_final/final-verification.md).
The earlier `finish_stock615_and_patch.py` helper is for the initial counter
capture; its create-only counter output already exists and must not be rerun.
`eight_parent.py` and `eight_replay_worker.py` bind only a fresh diagnostic
namespace and current-boot evidence, retaining the original numerical CORE,
source/component/CPU/native/raw-state and memory gates. The actual command
and all six worker environments are saved in its result directory.
The recipe comparison changes streams and allocator, so its summary deliberately
omits the old same-source driver-effect comparison. Historical complete-cycle
times also include fresh restoration, unlike this update/export replay.

For a future create-only repeat on the verified fork boot:

```sh
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/eight_training.py --label NEW_EIGHT_LABEL --preflight
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/run_eight_capture.py --label NEW_EIGHT_LABEL \
  --before patched615_pt_current_sys_v2
```

This scopes `NCCL_P2P_LEVEL=SYS`, P2P control and both async allocator aliases
to the owned services. Algorithms and protocols remain automatic. The separate
[protocol control](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/gpu_setup/patched615_pt_nccl_protocol_diag_v2/summary.md)
passed 3024 integer-exact checks; forcing Simple slowed small collectives and
gave no useful 64 MiB improvement. No global NCCL configuration changed.

`deep_current_parent.py` and `deep_current_worker.py` preserve the same owned
coordinator and full 24-round worker. `deep_profile_runtime.py` observes only
rounds2–3 with Nsight Systems CUDA/NVTX/OS-runtime tracing and selected Python
staging/loss ranges. PyTorch CPU operators cover only one first native MLP
forward call. CPU perf sampling is unavailable at the
host's paranoid level4. Tracing is diagnostic and cannot be used as an
unprofiled speed comparison; all original final numerical/state gates remain.
The completed corrected label is `patched615_pt_current_eight_deep_v3`; its first
attempt is retained as `patched615_pt_current_eight_deep` after an annotation
assumed a dictionary rather than the original `Segment`. Its owned unit closed,
all three collectors exited0, and the lease was released. The repaired smoke
uses the original `Segment` and checks exact toy gradients after capture stops.
The second attempt, `patched615_pt_current_eight_deep_v2`, completed the capture
window but hit the original192GiB service cap while processing full-round CPU
operator traces (roughly0.8–1.3GB JSON per GPU). Its failure/oom evidence and raw
traces remain diagnostic only; the lease and all GPU workers closed. The v3
CPU smoke is13KB and retains both full CUDA/NVTX windows and exact toy gradients.
`finish_deep_current_profile.py` waits for full natural closure, then checks
all six original gradients/state, actual profiler-worker identities and source
contracts before deriving CPU/GPU/copy statistics and an aligned timeline.
Its [validated deep summary](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/gpu_setup/patched615_pt_current_eight_deep_v3/deep-summary.md)
separates GPU coverage, CUDA copy payloads and API/kernel time. The
[diagnosis](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/gpu_setup/bottleneck_diagnosis.md)
also checks source-bound rank assignment and a four-CTA attention-backward
grid. Eight pending calls offer at most32 such CTAs across128/170SM GPUs;
this is a launch/resource bound, not measured occupancy or a qualification
of a larger stream count.

Run from `/home/kd/Desktop/proj/gemma_swe`. Result labels are create-only.

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/gpu_setup/run.py --label NEW_LABEL --repeats 3
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/gpu_setup/summarize.py benchmarks/results/gpu_setup/NEW_LABEL
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/gpu_setup/summarize_communication.py benchmarks/results/gpu_setup/NEW_LABEL
```

The suite measures isolated and concurrent six-GPU dense BF16 GEMMs, logical
VRAM copy bandwidth, pinned host-to-device/device-to-host bandwidth, official
CUDA peer capability/bandwidth/latency and simpleP2P validation, and six-rank
BF16 NCCL all-reduce/all-gather/reduce-scatter correctness and timing. NCCL
default and `NCCL_P2P_DISABLE=1` arms alternate order between repetitions.
CUDA timings exclude warmup; startup, raw timings, selected transports,
source/binary hashes, IOMMU domains, and 500 ms GPU telemetry are retained.
An unsupported simpleP2P test is a waiver, never a pass.

BF16 uses FP32 accumulation with reduced-precision reduction disabled.
RHS operands are contiguous `[K,N]`, matching the actual dense input-VJP
layouts. GEMM shapes are 8192×8192×8192 and the actual MLP VJP dimensions
1024×21504×5376 and 1024×5376×21504. One FMA counts as two FLOPs.

NVIDIA nominal dense BF16/FP32-accumulation peaks are 209.5 TFLOP/s for
RTX 5090 and 165.2 for RTX 4090. Memory bandwidths are 1792 and 1008 GB/s.
See the [NVIDIA specification](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf).
Dynamic clocks can exceed nominal clocks. The separately reported
clock-adjusted compute envelope uses 512 FLOP/SM/cycle and sampled NVML
SM clocks; it is an estimate, and can slightly underestimate the active
kernel envelope. Hardware counter results take precedence for pipeline
and DRAM utilization. Logical copy traffic counts reads plus writes and
is not a measured DRAM byte counter. Six-card aggregate VRAM bandwidth
describes six independent memory pools, not one shared interface.

Concurrent aggregate rates use summed actual work over the slowest
synchronized rank's batch wall interval. Comparing these with the sum of
isolated rates reveals host contention and synchronization effects; summing
per-GPU rates with different measurement intervals would overstate throughput.

Hardware counter capture on otherwise idle GPUs 0 and 2 (driver595 needs sudo):

```sh
sudo bash /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/counters.sh STOCK_LABEL
```

This captures a warmed BF16 GEMM and an out-of-L2 bandwidth kernel with Nsight,
plus PCIe ACS details. Profiling changes execution and replays kernels; these
counter results are separate from unprofiled throughput. It changes no driver
or boot setting. Do not overlap it with the benchmark or training replay.
One successful capture is enough; the same label cannot be overwritten.
On615, the per-user grant permits Nsight Systems sampling and the verified
user-installed Nsight Compute2026.3.1. `counters.sh` automatically selects
`/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/ncu` for a non-root caller:

```sh
bash /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/counters.sh NEW_LABEL
```

The older system Nsight Compute2026.1.1 still returned ERR_NVGPUCTRPERM on
the same fork boot and grant; the newer client captured both generations
successfully with unchanged kernels. The failed older-client data are retained.
The user installation's package checksum, CLI version and location are recorded
in `driver615/ncu2026_3_1/installation.json`. New captures record collector UID,
profiler path/version and kernel-source hash. Non-root PCI configuration dumps
can omit privileged extended fields. Driver595 still requires administrator access.

```sh
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/summarize_counters.py benchmarks/results/gpu_setup/counters-stock595
```

The summary is written beside the root-owned capture directory. Tensor pipeline
active cycles and counter DRAM throughput are reported separately from arithmetic
FLOP/s; active-cycle percentages are not interchangeable with FLOPS utilization.

The real model diagnostic uses exact saved first calls from the six original
group-5 rollouts, original factory25, the saved P4 adapter, rank-32/alpha-64
LoRA, CPU saved-activation offload, native Marlin forward and dense BF16 input
VJP. It records synchronized forward/loss, backward including FSDP,
gradient validation/clipping, AdamW, tokens/actions per second, and memory.
One warmup precedes three timed repetitions; adapter values are restored
before each. Optimizer moments are fresh local scratch, so this is a fixed-call
hardware diagnostic, not a continuation of research training. It does not
qualify the shared-cache CURRENT full group or its end-to-end speed.
TF32 and BF16/FP16 reduced-precision reductions are explicitly disabled, as
required by the native frozen-base input VJP.

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/gpu_setup/train.py --preflight --output /tmp/gpu-training-preflight
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/gpu_setup/run_training.py --label NEW_TRAINING_LABEL --repeats 3
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/gpu_setup/summarize_training.py benchmarks/results/gpu_setup/NEW_TRAINING_LABEL \
  --hardware benchmarks/results/gpu_setup/stock595_ceiling
```

Do not apply `6 × parameter_count × tokens` as a training MFU formula here:
the base is frozen W4, the input VJP is BF16, only LoRA is optimized, and
recomputation/offload change work and the critical path. During warmup only,
`flops.py` observes native group GEMMs and local floating ATen matrix products.
It estimates useful projections/LoRA/head work from required operand gradients
and attention from causal/window geometry. Timed repetitions are uninstrumented.
Covered executed work includes observed recomputation but omits custom attention
replay and padding. Both are BF16-equivalent arithmetic estimates, not instruction
counters. Training DRAM utilization remains unmeasured until separate traffic
counter profiling; NVML memory busy time cannot substitute for it.
Complete-group training speed requires a separately timed replay of the
qualified CURRENT configuration. Historical full-group evidence is
in `grpo_workstation_lab/reports/ROOT_actual_native_CURRENT_FAST2_shared_host_MLP_stream_cycle_qualification_v1.json`.

The separate `trace_training_worker.py` diagnostic marks the unchanged
fixed-call worker after its existing top-level synchronizations, with no added
sync. It requires the pinned `train.py` source hash and the original six-GPU
environment/benchmark lock. The completed host-path trace's `capture.json`
records its exact Nsight command, environment, source hashes and collector UID.
Its profiled timing is separate from the uninstrumented speed arms. To analyze
an existing completed capture without running GPU work:

```bash
/usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/summarize_training_trace.py \
  /home/kd/Desktop/proj/gemma_swe/benchmarks/results/gpu_setup/patched615_pt_training_host_trace
```

The analyzer verifies all six ranks' markers against worker timing, excludes
warmup/setup and clips/merges overlapping kernel/copy intervals. Group unions
are not additive. CUDA copy payloads exclude NCCL's mapped-host accesses;
no-activity intervals do not prove a CPU bottleneck. Raw profiler diagnostics
remain in the JSON. This client's CUDA-version fallback limits complete-coverage
claims; this trace does not establish the full CURRENT bottleneck.
The user-owned CUDA tracing client is now
`/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2/bin/nsys`.
Its completed `_2026_3_2` host-path trace loads CUPTI13.4 without the
older client's version fallback and verifies all required phase markers.
Possible NVTX collection warnings remain. This client is separate from
the unchanged hardware-metric collectors used in the matched speed arms.

The full-group benchmark uses the qualified CURRENT parent and original P4,
AdamW4/RNG and group5. `current_parent.py` adds a create-only benchmark identity
and NCCL transport logging/control; it retains the original arithmetic,
admission, resource bounds, exact raw-gradient comparison and export gates.
`run_current.py` measures the complete forward/backward accumulation loop and
charged setup/shared-cache/update/export time. It verifies natural service exit,
all six worker epochs, backing release and exported artifacts, then closes the
exact diagnostic lease. It does not modify campaign P6 or produce new rollouts.
A fresh all-six restore is excluded from this timing; the historical full-cycle
qualification includes one and must not be compared directly with this scope.
The system interpreter is required for the parent's pidfd ownership checks.

```sh
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/run_current.py --label NEW_CURRENT_LABEL --preflight
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/run_current.py --label NEW_CURRENT_LABEL
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/summarize_current.py benchmarks/results/gpu_setup/NEW_CURRENT_LABEL \
  --hardware benchmarks/results/gpu_setup/stock595_ceiling \
  --observation benchmarks/results/gpu_setup/stock595_real_model_v3/result.json
```

Use `--disable-p2p` for the matched NCCL control. All attempts retain their own
result directories. The current benchmark namespace is separate from the
previously consumed CURRENT experiments; their checkpoints and proofs are read
unchanged.

On this six-GPU host, the pinned fork exposes peer access but default NCCL2.29.7
uses SHM across the PHB/NODE paths. The process-scoped SYS control selects
P2P/CUMEM and passed the same collective correctness gates. Its training benefit
must be measured separately. These wrappers retain the original numerical
workers and gates and record their configuration hashes:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/gpu_setup/run_configured_nccl.py --label NEW_SYS_NCCL_LABEL
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/configured_training.py current --label NEW_SYS_CURRENT_LABEL --preflight
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/configured_training.py current --label NEW_SYS_CURRENT_LABEL
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/configured_training.py fixed --label NEW_SYS_FIXED_LABEL --repeats 3
```

Add `--disable-p2p` to the configured CURRENT command for the same SYS cutoff
with peer transport disabled. This setting is scoped to each benchmark process;
it does not change the service-manager or system environment. While CURRENT
owns its GPUs, use the system interpreter for `sample_current.py`, and the
benchmark interpreter for both `sample_pcie_current.py` and
`sample_pcie_health_current.py`; those two collectors import NVML bindings.
The one-time `continue_fork_training.py` completed the default fixed-call
control, then was interrupted by a host shutdown during the first SYS replay.
Its recorded boot and state belong to that attempt; do not relaunch it.
`run_current_capture.py` starts one fresh configured replay with all three
collectors, records their actual exit codes and generates the comparison:

```sh
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/run_current_capture.py --label NEW_SYS_CURRENT_LABEL \
  --before COMPLETED_CURRENT_LABEL
```

Add `--disable-p2p` for the disabled control. Labels remain create-only after
an interruption. A replay interrupted before its exact-gradient checks and
natural closure has no accepted training throughput. The first SYS attempt's
raw captures and explicit interruption receipt are retained. The user confirmed
a power loss; the fresh enabled SYS replay `patched615_pt_current_sys_v2`
completed with exact original gradients and all three collectors. Its same-boot
disabled comparison showed 6.82% lower loop throughput with SYS/P2P. One
replay per setting, separated overnight, does not isolate a causal P2P
regression. The separate three-repeat `patched615_pt_training_sys` phase
probe completed at 86.22 seconds/step, 12.80% higher throughput than the
overnight host baseline. The immediate `patched615_pt_training_host_return`
repeat completed at 133.71 seconds/step, giving an observed 1.55× SYS
throughput gain in this fixed-call probe. Conditioning changed materially:
that host mean is 37.49% slower than the overnight host mean. A fresh full
`patched615_pt_current_sys_disabled_return` capture completed at 2242.676s
for the separate shared-cache CURRENT configuration. Its nearby SYS control
was 1984.738s: 13.00% higher observed loop throughput, with exact original
gradients/state and the conditioning limits recorded in the comparison.

`model_work.py` reads checkpoint matrix shapes and checks its frozen-projection,
LoRA, selected-head and positional-product accounting against all six observed
first-call graphs. It estimates full-group attention from the saved sequence
lengths and causal/window geometry. The full CURRENT group contains 715,977
input tokens; its arithmetic estimate and explicit coverage are saved in
`benchmarks/results/gpu_setup/driver615/current-group-arithmetic.json`. Combine
this with a successful measured CURRENT loop duration for relative MFU;
the arithmetic estimate alone establishes no training speed.

For attribution, retain these arms: stock595 with original boot settings;
stock595 after verified IOMMU passthrough; stock615 with the same settings;
patched615 with mixed-generation libcuda; and patched615 with P2P disabled.
Finally restore stock615 and repeat a short communication control. Matching
driver firmware and user-space packages are mandatory. No driver, module,
service, BIOS, or boot mutation is performed by the measurement programs.

After the fork's default, SYS and SYS-disabled CURRENT captures, the fresh
disabled full return and all three fixed-call controls are complete,
stock615 restoration can reuse the validated
user counter capture in one maintenance step:

```sh
sudo /usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/finish_fork_and_restore.py
```

The replacement `patched615_pt_current_sys_v2`, additional
`patched615_pt_current_sys_disabled_return` full replay and all three phase
probes are complete, with exact original gradients and successful captures.
The closer full pair observes 13.00% higher SYS loop throughput, and the
nearby fixed-call probe 55.09% higher throughput; disabled-control timing
drift limits causal attribution. See the consolidated report for scope.
All actual maintenance gates, staged files and six stock-backup hashes
verified in `driver615/final-fork-maintenance-readiness.json`. Administrator
execution still needs the Linux sudo password and ComfyUI closed.
The gates require that return and the nearby `patched615_pt_training_host_return`
phase probe as well as the earlier controls. The interrupted first SYS
attempt cannot satisfy them. Five v3 checks recorded refusal while the return was incomplete, valid
real counter reuse and refusal of incomplete counters or failed collector
stops, with mutation subprocesses mocked.

The isolated fork counter probes are complete without sudo. The administrator
crash-record capture below already completed and found no retained pstore
records. Its create-only output must not be reused. The user's power-loss
confirmation establishes the reported cause; the empty capture alone does not.
The capture reused the validated counter probes:

```sh
sudo /usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/capture_fork_counters.py
```

It verifies the loaded fork and copies retained records without clearing them.
Its output is create-only. It changes no driver or boot setting; ComfyUI on
GPU 6 can remain open. An empty pstore does not establish the shutdown cause.
If no valid counter capture exists, it instead requires GPUs 0 and 2 to be idle
and runs the original root probes. The restoration helper accepts the validated
`counters-patched615_ncu2026_3_1_user` capture after its training gates are met.

This rejects incomplete training/captures and verifies the loaded fork before
profiling. Any kernel-counter failure prevents restoration. It then prepares
the saved stock615 modules/library for the next boot without unloading modules
or rebooting. Close all CUDA applications, including GPU6 ComfyUI, and save
desktop work before this administrator step; reboot after it succeeds.

`prepare_driver.py` stages exact NVIDIA 615.71.09-2ubuntu1 packages and pins
fork commit `c8bff5400e2fc8bda4cb9a141fb596aad607a35f`, plus local 595 rollback
package links. Package installation simulation and an offline library patch
test are saved beside the offline module builds. Compilation and staging
do not establish patch loadability, correctness, or performance.

After a new hardware arm:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/gpu_setup/summarize.py benchmarks/results/gpu_setup/AFTER_LABEL \
  --before benchmarks/results/gpu_setup/stock595_ceiling
```

Comparison rejects differing benchmark source/binary hashes. Communication
and training summaries also support `--before` for matching runs. Peer access,
selected NCCL transports, correctness, and real training receipts must all be
assessed before a benefit claim.

## Administrator steps and recovery

The original stock595 hardware, fixed-call training, full CURRENT group and
privileged hardware probes are complete. Their canonical labels are
`stock595_ceiling`, `stock595_real_model_v3`, `stock595_current_v3` and
`counters-stock595`. CURRENT took 2174.387 s for its accumulation loop and
2495.244 s including setup, cache construction, audit and export. Its loop
processed 329.28 input tokens/s and estimated useful model arithmetic reached
3.81% of the measured six-GPU BF16 reference. Training DRAM-counter utilization
has not yet been measured; the hardware probes cannot establish that value.

Prepare IOMMU passthrough first, retaining driver595 and all existing boot flags:

```sh
sudo bash /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/boot_passthrough.sh prepare
```

This backs up GRUB configuration, writes one marked drop-in with
`amd_iommu=on iommu=pt`, and regenerates GRUB. Passthrough removes DMA isolation,
as required by the fork. Save desktop/GPU work and reboot manually. The script
does not reboot. After returning, verify the actual GPU domains before any P2P
test; a boot argument alone is insufficient:

```sh
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/verify_arm.py --arm stock595 --passthrough \
  --output benchmarks/results/gpu_setup/driver615/stock595-pt-arm-verified.json
```

Repeat the hardware suite as `stock595_pt` and CURRENT as `stock595_pt_current_v4`
before upgrading. Repeat the fixed-call diagnostic as `stock595_pt_training_v2`
for matched forward/backward timings. Use corresponding summary programs
and `--before` with the original labels. This separates the boot-setting effect
from the driver effect.

After each reboot, freshly hash the model before the CURRENT preflight:

```sh
CUDA_VISIBLE_DEVICES='' uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/gpu_setup/boot_evidence.py
```

The create-only proof binds the current boot and full model content to the
original receipt. The benchmark parent retains every historical first-cycle
source/state/hash check, with that cycle's boot compared against its original
boot rather than represented as a newly executed cycle. Numerical code,
original P4/AdamW4/RNG, exact raw-gradient gates and exports are unchanged.
The original cache-plan generator also refreshes checkpoint file-stat fields;
all layouts, shapes, offsets and other metadata must match the original.
The original `stock595_current_v3` predates this metadata adapter; its wrapper
hash differs, so automatic source-matched CURRENT comparisons begin with
`stock595_pt_current_v4`. Retain the original run as separately scoped evidence.
`stock595_pt_current` retains the failed pre-GPU attempt with the old device ID.
`stock595_pt_current_v2` retains the pre-GPU failure caused by sorting plan keys;
the successful cache format must preserve the original parameter order.
`stock595_pt_current_v3` and `stock595_pt_training` retain worker preflight
failures on the historical rollout model receipt. `replay_worker.py` binds
only that exact archived receipt to the freshly hashed identical model before
calling the unchanged original entry. All other model proofs retain the
original check. The fixed-call worker CPU preflight passes without CUDA.
All later CURRENT arms use the same four pinned benchmark sources.

`driver_switch.py check` verifies the pinned packages, offline builds and
four-byte libcuda patch without changing the system. The maintenance commands
below require root, completed baseline gates, kernel6.8.0-51, actual identity
IOMMU domains, and all CUDA applications closed, including ComfyUI on GPU6.
Each prepares files for the next boot. Save desktop work and reboot immediately
after a successful maintenance command, before opening CUDA applications.

```sh
sudo /usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/driver_switch.py stock615
```

The stock upgrade saves exact original595 modules/library, simulates the local
18-package transaction, rejects removals, unstaged packages or external archive
locations, installs matching 615 user-space/firmware/open modules, and updates
initramfs. The first attempt failed before package changes because
`--no-download` prevented APT from preparing the local archive paths. The
corrected installer validates local archive locations and preserves an existing
backup only after matching its hashes against the installed files. The local
acquisition preflight passed without installation; the failed log is retained.
The corrected installation completed: all 18 packages are configured, all five
kernel6.8.0-51 modules match the staged stock source versions, and libcuda matches
the expected hash. `driver615/stock615-preboot-verified.json` records the on-disk
verification before reboot. Stock615 was loaded and verified for its control. After each stock reboot, verify
`--arm stock615 --passthrough`, then measure `stock615_pt`,
`stock615_pt_training` and `stock615_pt_current`. Use those controls to isolate
the fork from the upstream driver upgrade.

```sh
sudo /usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/driver_switch.py patch615
```

For the initial stock615 arm, this helper collected the isolated probes
and prepared the fork in one administrator step:

```sh
sudo /usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/finish_stock615_and_patch.py
```

This requires completed hardware, full CURRENT and fixed-call controls, the
verified loaded stock615 core/library, identity domains and no CUDA owners.
It writes a fresh `counters-stock615_root` capture, validates both kernels on
both selected GPUs, writes their summary, then invokes the existing patch step.
Any counter error stops before driver changes. The failed non-root
`counters-stock615` directory stays intact. Close ComfyUI and save desktop work
first; reboot manually after the successful `patch615 prepared` message.

The patch saves exact installed stock615 files and atomically replaces all five
modules and the matching libcuda with the checksum-verified staged files. It
checks module selection, updates initramfs, and restores the stock files if the
operation fails. After reboot, verify `--arm patched615 --passthrough` before
testing same-generation and mixed-generation peer access. Measure
`patched615_pt`, `patched615_pt_training` and `patched615_pt_current`, then a
matched full CURRENT control with `--disable-p2p`. Retain counter captures for
each arm separately. The maintenance scripts do not unload live modules.

To prepare stock615 recovery, including from a boot where NVML fails:

```sh
sudo /usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/driver_switch.py restore615
```

To restore matching595 packages and the saved original595 modules/library:

```sh
sudo /usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/driver_switch.py rollback595
```

To restore the original boot flags:

```sh
sudo bash /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/boot_passthrough.sh restore
```

Recovery also requires a manual reboot. Keep kernel6.8.0-51 during the comparison;
the fork is installed only for this kernel. Package updates or a DKMS rebuild
can replace the experimental modules, so rerun loaded-arm verification after
every reboot. Stock595/stock615 recovery files and installation logs live in
`benchmarks/results/gpu_setup/driver615`.

## Riser paths and training hardware sampling

The user reports one 5090 and two 4090s on 900 mm Lian Li cables, with the
remaining cards on 600 mm cables. GPU-index mapping and exact SKUs are unknown;
`benchmarks/results/gpu_setup/riser-layout.json` preserves that distinction.
Each measured PCIe payload rate covers the GPU copy engine, cable, host port
and host memory together. A cable-only loss needs a controlled physical swap
on the same GPU/slot with the other settings fixed.

The original three-repeat host-transfer measurements reach 85–91% of a
Gen4 ×16 encoding ceiling (31.51 GB/s per direction before packet overhead).
Six concurrent transfers reach 125.73 GB/s H2D and 107.58 GB/s D2H, or 76.0%
and 64.4% of the sums of measured isolated transfers. These show a shared-path
or concurrency limit without identifying its cause. The host ports currently
expose Gen4 capability; a 5090's Gen5 device capability alone cannot increase
the active path rate.

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/gpu_setup/pcie_health.py --label NEW_PCIE_HEALTH_LABEL
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/summarize_pcie.py benchmarks/results/gpu_setup/NEW_PCIE_HEALTH_LABEL \
  --hardware benchmarks/results/gpu_setup/STOCK_HARDWARE_LABEL \
  --pci-capture benchmarks/results/gpu_setup/counters-STOCK_LABEL/pci-acs.txt
```

The stock595 health check observed Gen4 ×16 on every selected card, stable lane
widths and no software-visible AER/replay-counter increases during the original
isolated calibration. An earlier privileged PCI snapshot contains latched
correctable-error flags on GPUs2/4/6; their age/frequency is unknown. Zero
software-counter changes do not certify signal integrity. GPU6 is not loaded
by the health check; its root port exposes ×8, matching the board's one ×8 slot.
The passthrough preparation also saves the installed DIMM population/speed via
`dmidecode` for assessing the shared host-memory ceiling.

For actual CURRENT device activity, start the unmodified full-group benchmark,
then run this while its recorded owner is live:

```sh
sudo /usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/gpu_setup/sample_current.py \
  /home/kd/Desktop/proj/gemma_swe/benchmarks/results/gpu_setup/NEW_CURRENT_LABEL
```

This waits for the actual all-action audit and runs separate Nsight Systems
sessions for the three Ada and three Blackwell cards. It samples hardware
without changing worker code and stops at the first preclip receipt, leaving
the benchmark to finish and close naturally. Use the same capture on stock615
and patched615. Stock615 non-root hardware-metrics collection completed on all
six GPUs during the full CURRENT replay; failed starts retain logs and stop only
the sessions created here.
The sample window excludes collector startup and includes post-loop gradient
checks. Report its exact scope and diagnostics instead of calling it a precise
full-loop or per-kernel counter measurement. GPU5 metrics include the desktop.

`host_memory.py` compiles the official STREAM source with three 1 GiB arrays
and measures 4/24/48 threads in three independent runs. The stock595 CPU copy
reference reaches 117.17 GB/s at 24 threads; 48 threads reach 84.77 GB/s.
Copy, Scale, Add and Triad all pass the original numerical validation. These
logical CPU read/write rates are workload-specific and cannot be equated
directly with one-way GPU DMA or actual DRAM-counter bytes. DMI confirms four
64 GB dual-rank DIMMs in four channels at 4800 MT/s. Their configured payload
reference is 153.6 GB/s (four × 4800 MT/s × eight bytes), below the 189.05 GB/s
sum of six independent Gen4 ×16 links. Passthrough transfers reach 127.59 GB/s
H2D and 114.31 GB/s D2H, 83.1% and 74.4% of that DDR reference; these ratios
are not DRAM-counter utilization. See `driver615/host-memory-topology.json`.
Raw source, compiler flags, binary/source hashes and results are retained in
`benchmarks/results/gpu_setup/stock595_hostmemory`.

The user installed the root-owned `gpu-setup-profiling-access.service` using
`sudo bash benchmarks/gpu_setup/profiling_access.sh`. On each boot with driver
610 or newer, its root-owned helper grants only `kd` read access to NVIDIA's
`profiler-device` capability and prevents nvidia-modprobe from resetting that
ACL. Historical driver595 lacked this capability and needed sudo. The loaded
driver615 now permits kd's capture directly. Verify the capability ACL and a non-root capture
after reboot. `sample_current.py` now relies on driver permissions rather than
requiring UID0. The rejected all-user modprobe setting was not installed.
[NVIDIA profiling permissions](https://developer.nvidia.com/nvidia-development-tools-solutions-ERR_NVGPUCTRPERM-permission-issue-performance-counters).

Stock615 boot `097856da-8ae1-4d17-941f-cb889a66b507` passed loaded-arm and
fresh-model/cache-plan verification. The capability grants read access only to
`kd`, with `DeviceFileModify: 0`. The non-root simultaneous Ada/Blackwell smoke
capture exported hardware rows for all six training GPUs; its idle observations
are in `driver615/profiler-preflight-stock615`, separate from training metrics.
Nsight device indices changed after this upgrade; selection uses PCI bus IDs
and the report verifies each sampled UUID. Ordinary collection on615 uses:

```sh
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/sample_current.py benchmarks/results/gpu_setup/NEW_CURRENT_LABEL
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/summarize_current_metrics.py \
  benchmarks/results/gpu_setup/NEW_CURRENT_LABEL/hardware-metrics
```

The counter report joins names by both event type and metric ID, and uses
NVIDIA's device-ID encoding and exported UUIDs. It reports per-GPU SM/tensor
activity, DRAM read/write interface utilization and PCIe throughput percentages,
with achieved frequencies, windows, clocks, extrema and diagnostics. These
metrics do not establish hardware FLOP counts or DRAM GB/s. `--before` compares
matching collector sources, metric definitions, scopes and Nsight versions.
GPC clock exports retain Hz despite the MHz label. The report restores unsigned
32-bit values before aggregation to handle this Nsight version's signed export
bug, then scales to MHz; raw exports remain unchanged.

`stock615_pt_current` completed with exact gradients: 1976.133 s in the loop,
362.31 input tokens/s, and 4.04% of the measured useful BF16 reference. Both
generation-specific collectors exported approximately 100 samples/s on every
training GPU. The separate NVML collector achieved 3.985 samples/s over 1976.3 s.
These observed windows differ from the late stock595 capture; their means
cannot establish an isolated driver or transport effect.

For passive link-health observations during a later CURRENT arm, start:

```sh
uv run --no-project --python /usr/bin/python3 python \
  benchmarks/gpu_setup/sample_pcie_health_current.py \
  benchmarks/results/gpu_setup/NEW_CURRENT_LABEL
```

This reads link generation/width and AER/replay counters at five-second
intervals, without creating CUDA work. The stock615 late window spans 135.3 s;
all six training paths remained Gen4 ×16 with zero observed error deltas.
Shared upstream counters cannot identify one riser, and zero deltas do not
certify signal integrity. Each capture retains its source hash and exact window.

`stock595_pt_current_v4` completed without hardware instrumentation: 2225.914 s
in the training loop, 321.66 input tokens/s, and an estimated 41.26 useful
TFLOP/s. All six gradients matched the original reference and the run closed
naturally. `stock595_pt_current_v5` repeats the same four pinned benchmark
sources and also completed with exact gradients: 2247.453 s in the loop and
318.57 input tokens/s. Keep its timing separate from the unprofiled baseline.
`stock595_pt_training_v2` completed three measured fixed-call repetitions:
140.406 s/step, with rank0 averaging 48.554 s forward and 91.823 s backward.
`sample_pcie_current.py` records NVML PCIe traffic without sudo. The v5 capture
observed 677.3 s late in accumulation, achieving 4.01 samples/s per GPU despite
a 10 Hz target because queries were sequential. Its 20 ms driver snapshots
do not integrate all PCIe bytes or establish an exact whole-loop average.

The user installed `stock595_counter_access.sh`, which allows five exact Nsight
commands for `kd` and stores profiler exports under the root-owned
`/var/lib/gpu-setup-counters/stock595_pt_current_v4` directory. The original
start rules included `--trace=none`, which this installed Nsight version rejects.
`repair_stock595_counter_access.sh` validates and removes that option without
expanding the grant. The v5 collector uses the fixed session/output names from
the installed grant while its receipt identifies the actual v5 training owner.
Failed captures stay intact; `--retry` creates a timestamped sidecar directory.
Verify successful startup and exported samples before claiming hardware data.
