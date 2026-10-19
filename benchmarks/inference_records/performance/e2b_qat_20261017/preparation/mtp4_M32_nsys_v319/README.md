# Current MTP4/M32 bottleneck diagnostic

V319 was queued on19October at02:05:57UTC and admitted at02:06:25.561189UTC.
It completed at02:20:14.155353UTC with exit0 after828.59421seconds.
It follows the user's request
to reduce frequent checks: reuse unchanged successful regressions, perform
the required admission check, then one combined final closure. The primary
admission observation and terminal queue check are retained. No repeated
live source hashing or unchanged test suites were run.

The latest unprofiled V312 measurement is36.4500–36.5148% useful MFU over120s.
One original warmup context overflow keeps the full campaign unqualified;
the ten-minute >50% target and original zero-loss paired accuracy remain unmet.
Closing the gap from36.45to50 requires about37.2% more useful work per second.
The small five-query tile investigation is deferred until a current profile
supports further operation work.

This diagnostic preserves V312's native MTP4/standard/QAT/BF16/M32/local2D,
V2/uni/async, DP6/API6/B128/P8192/setup8/.95KV, original actor tasks/tools/
sampling,32K ceiling and byte-exact initial15K adaptive state. Only the existing
supervised5s process-tree CUDA/graph capture and fresh namespaces are added.
The original warmup failure is retained rather than hidden by a state change.

The actual frozen configuration and Docker binding functions pass the
CPU check with construction mocked: no container/model/GPU was started.
The job pins580 local sources. Cost is exclusive GPUs0–5,24CPU,
188GiB Docker/208GiB queue RAM,480s warmup+120s observation and1800s total.
GPU6 and unrelated services are excluded. Expected execution is about15minutes
after admission, bounded by30minutes; reaching50% has no defensible ETA yet.

V319's original worker ledger is valid with zero invalid records over120seconds
after480seconds warmup. Its provisional worker readout is28.1334–28.1506% useful
MFU,47179.53 uncached prefill tokens/s and15034.79 sampled output tokens/s.
One measured context/task failure is retained. This profiled result is not a
new best, and profiler overhead/dynamic trajectories prevent a causal comparison.

The V320 CPU audit ran02:27:10–02:27:18UTC and exited1 after7.92seconds:
its inherited log selector reads the Nsight launcher stdout, which has no
M32 headers. The actual serving stdout in `nsys_capture/native.log` contains
all six distinct source-matching headers. V324 retains the complete original
580-pin GPU queue and53-pin failed CPU queue, including partial outputs.
The corrected57-pin CPU326 audit changes only that source-log input and binds
its original SHA. All six-worker, numerical, ledger, source/hardware and trace
guards remain unchanged. CPU326 completes at02:52:29UTC with exit0 after19.15s.
All580source pins,21hardware artifacts, six M32/native-MTP guards, capture
clock joins and exact per-GPU conservation pass. Its57source pins and61CPU
queue/source/worker files are retained. The original CPU320 failure is unchanged.
It reuses the completed V313 accounting,
source/M32/native-counter/retention checks, corrected V262 trace-clock/launch
joins, V314 per-GPU conservation and V266 named-kernel inventory in one job.
Full-campaign context failures are reported separately. Unchanged math,
numerical tolerances and quality gates remain binding. Raw traces stay on Alex;
sources, manifests, attempt evidence and failures remain retained. Graph spans
do not identify internal kernel phases or establish useful MFU.

The audited worker MFU remains28.1334–28.1506%, with one measured failure on
canonical#96 `requests_6589`:32723prompt tokens plus the original768-token
reserve exceed32K. The unchanged adaptive policy learns14K; its exact final
state is retained. Six-board mean power is2412.17W and energy289460.99J;
aggregate DRAM read/write is1662.63/443.18GB/s over the same120seconds.

The actual5.000309s capture has all activities joined to their launch APIs.
Submission-late gaps occupy7.82–28.20% of individual board activity spans.
Named-kernel sums attribute41.48–50.44% to Marlin and31.59–39.49% to attention;
graph spans are separate and their internal phases remain unlabelled.
Host usage averages23.22cores and reaches187.98GiB of the188GiB limit, with
427new maximum-limit events,3788800direct-scanned pages (15.52GB at4KiB/page)
and18.99% some/0.193% full I/O pressure. No CPU throttling or OOM occurs.
These observations motivate the host-capacity/CPU investigation; they do not
prove which CPU stage causes the launch gaps or a causal memory speedup.
