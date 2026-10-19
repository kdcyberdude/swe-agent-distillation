# Native MTP4 with a larger KV budget

V281 completed480s warm-up and120s measurement but its original ledger flags
1,408 measured request records. Initial inspection confines invalid records
to rank3, with31 native cumulative preemptions versus0 elsewhere. That run is
not a qualified MFU result. V289 separately retains and audits the failure;
the valid unprofiled V253 short-screen best remains26.06–26.28%.

The V291 preparer ran at21:15UTC and produced455 source pins. Its one capacity
change is `gpu_memory_utilization=0.90 -> 0.95`; fresh port/state/output paths
keep original inputs intact. It preserves native MTP4, QAT/BF16 target and
verified BF16 assistant, standard verification, original arithmetic/observer,
V2/uni/async/local2D, DP6/API6/B128/P8192/setup8, actor tools/sampling,32K and the
exact initial16K compaction state. Benchmark and runtime sources are unchanged.

The retained480warm/120s peak-memory samples leave over2GiB per card after an
estimated extra0.05 of physical VRAM. That calculation is a budget estimate,
not a measured candidate peak. The actual unchanged runtime config-binding
function with ADK construction mocked forwards0.95 and preserves all other
kwargs; the actual Docker argv function preserves24CPU/188GiB and the single
read-only assistant mount. Assistant/witness hashes and port21091 bind/close
pass. No new GPU/model call or arithmetic change occurs in preparation.

One24CPU/188GiB Docker/208GiB queue,1800s-bounded exclusive GPUs0–5 performance
job was queued as of21:16UTC behind existing owners and the V289 diagnostic.
It started21:24:01UTC and closed successfully at21:37:34 after813.26s.
All455 source pins reverify at admission, all six actual ledgers confirm
MTP4/async and matching accounting/storage sources, and the native server
command uses0.95. Measurement ran21:34:51–21:36:51UTC. The original ledger
is valid with zero invalid records and reports33.2768–33.7299% useful MFU,
57,834.53 uncached prefill tokens/s and15,849.27 sampled output tokens/s.
Completed-call output is7,095.98 tokens/s. The independent core V292/V293
reports and V305 completion check verify these same-window totals, with
455 source pins,21 hardware artifacts and exact per-GPU conservation.

This is not a clean candidate: one measured context/task failure on #69
`fastapi_14455` offers32,124 prompt tokens, which plus the original768-token
reserve exceeds32,768. The existing policy backs off16K->15K; original actor
stderr, official/host results and partial attempt remain intact. The state is
learned by the original algorithm; no context guard or compaction code changes.
The two measured minute lower bounds are35.10% and31.36%. No new best promotion,
paired accuracy, causal speedup or sustained qualification follows.

Six boards average2671.22W and320.55kJ; aggregate DRAM read/write is
1802.12/492.65GB/s, with complete same-window hardware/power coverage.
GPU6 is excluded. The real480s warm-up/120s unprofiled window must establish
whether native preemption/accounting invalidity disappears and measure useful
prefill/generation, committed MFU, six-board power/energy and DRAM/PCIe over the
same interval. All assistant/rejected/scheduling work remains in wall/energy.

The27-pin V292 CPU job ran22:14:45–22:15:02UTC. It completed both core reports,
verified native MTP on all six ranks and retained1,525 attempts/3,050 snapshots.
Sampled measured preemption counters remain0 on all six ranks. V293 independently
conserves every per-GPU MFU/prefill/sampled total. The host averages23.23 cores,
peaks at182.60GiB and has24.04% some/0.15% full I/O pressure, without CPU
throttling or OOM events.

The original CPU job nevertheless exits1: its final wrapper namespace uses the
old V281 record prefix for the episode-index lookup. V305 retains that failure,
all27 source pins and33 queue/source/worker/report files. Its read-only recheck
verifies the completed reports, correct V291 episode/context indexes and scalar
per-GPU conservation without rerunning or overwriting either auditor output.
The old reader, failed receipt and context failure remain unchanged; the screen
reports `valid_short_screen=false` and is not promoted.

No V281 relabeling, changed ledger gate, task-quality or causal speedup claim
follows. Sustained600s/all-ten-minute >50% and the original paired zero-loss
accuracy protocol remain unqualified. Retain every failed/partial attempt.
