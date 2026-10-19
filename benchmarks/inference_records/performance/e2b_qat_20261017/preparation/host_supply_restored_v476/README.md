# Restored setup16 serving screen

V476 runs the preserved QAT/BF16/native-MTP4/M32/local2D/guarded-q5 policy on
exclusive GPUs0–5, with26CPU threads,16 workspace setup slots,208GiB queue RAM
and a200GiB Docker cap. It uses480seconds of warmup followed by a120second
measurement, within the original1,800second whole-job bound. The64GiB startup
and16GiB runtime disk guards remain. All runtime storage is on Alex.

The frozen source bundle is unchanged except for the rebuilt seed path and fresh
port/state paths in run-config.json; reversing those three fields reproduces
the previous config. The initial adaptive state is byte-identical, the compiler
seed is verified, and CPU477 passes actual preload plus two independent private
forks without importing Torch or initializing CUDA. The final GPU manifest has
736 source pins. Actor, input, sampling, stopping and useful-work policies are
preserved.

The GPU job exits0 at16:50:14UTC on19October after818.15seconds, without a
timeout. The original Docker container is absent after completion. The native
ledger reports34.0825–34.3471% useful MFU,59,164.76 uncached prefill tok/s and
17,412.61 sampled tok/s over the complete120second window. Six-board mean
power is2,597.45W, observed integrated energy311,693.51J and aggregate DRAM
read/write1,893.09/470.55GB/s. DRAM/PCIe and power coverage pass. These are
runner results pending independent closure, not a new best or a causal setup
speed comparison.

Two measured context failures and one measured task error reject this as a
clean short screen. The full campaign includes three context failures; the
adaptive threshold backs off14K→11K. All provider errors are deadline
cancellations. Neither starting from a different adaptive state nor relaxing
the context/error gate is implied by this result.

The independent CPU478/479 closure is queued after the successful terminal
GPU receipt and complete measurement window. It rederives
useful MFU, uncached prefill, sampled-token throughput, same-window board
power/energy, DRAM/PCIe coverage, actual contexts/errors and per-GPU total
conservation. CPU480 separately reconstructs setup-slot supply using the original
event-prefix/interval arithmetic with16 slots, source hashes and full-window
coverage. Native venv creation precedes this gate and is not part of its hold
duration. Both audits respect the other session's controlled performance run.
This120second screen establishes neither a600second/all-ten-minute milestone
nor zero-loss task quality. The retained best stays36.45–36.51%.

See the [prospective contract](prospective_contract_v476.json),
[source/config proof](CPU_preparation_v476.json), and
[closure manifest](closure_job_v478.json).
