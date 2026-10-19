# Loaded native setup-stage observation

The V476 screen does not improve MFU. Its independent audit finds setup holds
of9.35seconds with16 slots98.0% busy,23.50mean host cores and56.28%some I/O
pressure. Existing serial CPU profiles and aggregate gate holds cannot locate
the loaded cost. This diagnostic observes the same full actor workload before
changing extraction, installation, Git, caching or concurrency.

The observer forwards the original native calls and records only the first
venv creation plus seven setup stages per actor: wall timestamps, process and
reaped-child CPU, I/O block and page-fault deltas. It captures no arguments or
results. It enters before the existing setup gate, so venv creation remains
outside the gate; gated stage timers exclude acquisition waiting. Function
identities and the manager's class descriptor restore on normal and exceptional
exit. Overlapping actor times are not additive wall-window fractions, and
between-stage residuals do not establish removable or causally attributed time.

CPU485 exits0 after7.75seconds. Four forwarding, exception, descriptor and real
gate-order regressions pass. The pinned native image then preloads the actual
frozen runtime and forks two private async setups for canonical#1 `rich_3471`
and#8 `requests_7505`. All16 stages complete, native source hashes and clean
baseline trees verify, gate bounds and callable restoration pass, and parent
and final child processes have one thread without Torch/CUDA. No actor or
grader runs in this witness.

V486 exits0 at17:27:23UTC after825.07seconds, with782 source pins and no timeout;
its original container is absent. The runner's120second ledger reports
32.7237–32.8162% useful MFU,57,284.53 uncached prefill tok/s and16,000.10 sampled
tok/s. Six-board mean power is2,522.33W with302,679.07J observed energy; aggregate
DRAM read/write is1,768.91/453.30GB/s. Hardware/power coverage passes, but one
measured context failure rejects a clean short screen. This does not isolate
observer overhead or establish a new best.

The frozen source delta is one context wrapper in runtime.py, the new
observer dependency and fresh port/state paths; exact inverse checks pass.
Initial adaptive-state bytes, target/checkpoint, QAT/BF16/nativeMTP4/standard
verifier/M32/local2D/guardedq5, DP6/API6/B128/P8192/.95KV/32K ceiling, actor
inputs/tools/sampling/stops/caps and setup16/26CPU remain. Bound:480seconds
warmup,120seconds measurement,208GiB queue/200GiB Docker RAM,exclusive GPUs0–5,
1,800seconds whole job,64/16GiB Alex disk guards. The independent original
work/counter/energy/context/per-GPU closure487/488 exits0 after20.00seconds,
verifies all782pins and21hardware artifacts, and preserves the failed context
qualification. Stage accounting489 exits0 after2.13seconds. It runs four
CPU regressions and requires the correct observer header, sequential first
calls, venv-before-gate order and duration conservation; cancelled/crossing or
nonquiescent work stays partial. Partial failures remain evidence. No speedup,
quality or600second milestone is promoted.

The loaded extraction stage dominates the observed setup spans:176 fully
contained calls have9.307seconds mean/7.538seconds median wall time, versus
0.914seconds mean/0.624seconds median process-plus-child CPU. Baseline Git work
has0.370seconds median; native editable/dependency installation returns almost
immediately on this subprocess backend. Across175 complete contained gates,
median hold/native-stage sum is8.387/8.377seconds, with0.00748seconds median
between-stage/observer residual. Per-stage cohorts differ, so their medians are
not an additive decomposition or causal speedup estimate. Venv creation is
outside this gate and still measures3.895seconds median under load.

All86 first-stage exceptions end after the fixed measurement budget; none is
fully contained or ends in the measured interval. They remain partial teardown
evidence, with no individual cause or accuracy verdict inferred. The
[extraction feasibility check](../extraction_feasibility_v491/README.md) starts
with private clone capability, before changing snapshot/cache behavior.
