# Wall-window bounds within the existing best short run

This is a read-only analysis of the original V312 run, not new inference or a
new configuration. The source has a32K ceiling and variable actual occupancy;
these windows do not establish uniformly full32K work.
CPU426 exits0 after7.82seconds with1CPU/2GiB/180second bound.
It verifies eight inputs totaling1,043,207,518bytes, processes10,539measured
steps, and exactly conserves the original120second MFU/prefill/output totals.
Five CPU regressions cover exact edges, crossing/disjoint steps, invalid
intervals and rebinning bounds. All source/queue snapshots and results remain
retained.

The [complete bin readout](closed_frontier.json) includes1/5/10/60/120second
windows with the original whole-step lower/upper policy and1124.1TFLOP/s
BF16/FP32-accumulation denominator. No lower bound exceeds50%. All twelve
aligned10second windows have upper bounds below42.2642%. One5second upper
bound reaches50.7370%, while1second upper bounds are much wider because whole
steps cross boundaries; these upper bounds do not demonstrate50% achievement.
This does not establish a hardware ceiling or cover all sliding windows.

CPU427 exits0 after2.04seconds and verifies three additional board/SQLite
inputs totaling390,407,643bytes. The unchanged board-energy and DRAM/PCIe
readout functions join the three declared descriptive extrema. All six-board
power and all DRAM/PCIe coverage checks meet the original99.5% requirement.
Full per-GPU counters, observed energy and native PCIe units remain in the
[same-window hardware record](selected_hardware_v427.json).

| Existing-run interval | Useful MFU bounds | Prefill tok/s | Sampled tok/s | Board W | DRAM read/write GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full120s reference | 36.45–36.51% | 64,134 | 17,230 | 2,718 | 1,887 / 520 |
| Highest5s lower bound,75–80s | 44.00–46.64% | 85,892 | 13,080 | 2,837 | 1,605 / 543 |
| Highest10s lower bound,90–100s | 41.21–42.14% | 78,322 | 14,811 | 2,827 | 1,732 / 546 |
| Lowest10s lower bound,60–70s | 29.50–30.72% | 45,845 | 19,500 | 2,597 | 2,068 / 484 |

Token rates use fully contained original steps; short-window boundary losses
remain. Selected5/10second observed energies are14,183.91J,28,273.51J and
25,967.04J. Power excludes the host. These extrema are descriptive selections
from an existing dynamic workload, not equivalent-work speedups or causal
architecture comparisons.

The93complete server snapshots average368.97running requests across the768
lane ceiling. Across the twelve10second bins, running-count versus lower-MFU
Pearson correlation is0.025. Higher-MFU selections have more prefill and lower
sampled-output rates and DRAM reads. This documents workload-mix variation;
running counts alone do not identify a supply bottleneck, and no bandwidth or
compute hardware limit follows. All requested metrics must remain joined when
assessing the next actual configuration.

The prepared seeded-setup screen still needs actual disk admission or the
pending explicit system-disk exception. The original full quality comparison
is inconclusive, and the >50%600second/all-ten-minute/zero-loss goal remains
unachieved. This analysis changes neither serving arithmetic nor qualification.
