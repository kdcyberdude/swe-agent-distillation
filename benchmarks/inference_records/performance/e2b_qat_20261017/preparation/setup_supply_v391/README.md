# Native setup supply and private pip bootstrap

The next bounded serving screen is prepared but not enqueued. Its CPU gates
pass; scratch headroom is below the unchanged64GiB startup requirement. The
best audited short ADK useful MFU remains36.45–36.51%. There is no new GPU,
600second sustained or unchanged task-quality result from this work.

Closed-run [V391 event-prefix analysis](report.json) rejects PID-slot imbalance
as an optimization target. All eight setup slots are busy99.9846% of V312 and
99.9749% of V331's120second windows. Approximately273/268actors wait on average;
median acquisition waits are176.7/215.4seconds and holds4.33/4.77seconds. Every
consumed original actor-log prefix has a length/hash. Static slot reassignment
cannot materially improve this measured utilization.

[V392 profiles](closed_profile_v392.json) unchanged native setup on canonical
#1 `rich_3471`, #4 `fastapi_14873` and #8 `requests_7505`. It exits0 after13.44s,
with two CPUs,4GiB container/5GiB queue RAM and no GPU/model/grader. Native
virtual-environment creation costs1.59–1.60seconds and about1.56CPU seconds per
actor. Snapshot extraction costs0.16–0.91seconds; baseline Git commits cost
0.02–0.10seconds. The loaded slot holds are longer than this small CPU profile;
these timings do not by themselves predict loaded serving improvement.

The candidate copies the exact installed native pip bootstrap from a read-only
seed into each fresh private environment. Standard-library venv creation still
creates its interpreter/configuration/activation scripts normally. Entry-point
paths, compiled-code filenames and RECORD hashes are relocated to that private
environment. There are no shared writable package inodes or installer/version
changes. Only a separate frozen preparation enables this bootstrap; installed
ADK/vLLM packages and existing prepared workers are unchanged.

V393's actual-image native/seeded/native witness exits0 after25.03seconds. All
nine environment file inventories, source bytes, modes, represented bytecode,
valid RECORD entries, pip CLI outputs, package lists and import paths match
after environment-path normalization. A deliberate private source mutation
leaves the read-only seed, other environments and a subsequent fresh environment
unchanged. Median start times are1.6007/0.2908/1.5914seconds:5.50×/5.47× bootstrap
speedups. Each environment remains private and still occupies its own storage.

V400 exits0 after7.85seconds and validates the actual frozen ADK preload and
two real setup forks. The parent stays single-threaded without Torch/CUDA; both
children create private environments and run pip. V396's UID/capability fixture
error and V398's Docker-socket EOF before container startup remain retained.
The [combined independent audit](closed_audit_v399.json) preserves all four
queues/source snapshots and rederives all timing medians. It additionally checks
4,950full bytecode signatures across ten retained environments, explicitly
including nested filenames, line tables and exception tables. Its first host/
container namespace-normalization error is separately retained and corrected.

The isolated V395 preparation preserves the V353 target/checkpoint, BF16 state,
native MTP4 verification, M32/local2D and guarded q5 policy, DP6/API6,
B128/P8192/.95KV,32K ceiling, original task/tool/sampling/stopping/cap policy and
byte-exact initial14K adaptive state. It adds the witnessed pip seed, setup8→16
and native CPU quota24→26 matching the26CPU queue allocation. Exact inverse
source/config proofs and frozen Docker bindings pass. V402 adds explicit seed
manifest/file validation before the standard runner and binds the completed CPU
gates. Its prospective bound is480s warmup/120s measurement,200GiB Docker/
208GiB queue RAM,1800s total and exclusive GPUs0–5. All original hardware/work/
retention observers remain; same-window MFU, prefill, output, power/energy and
DRAM/PCIe metrics must be read from that actual run. Dynamic trajectories do
not establish causal speedup or zero-loss task accuracy.

The [cache cleanup proposal](cache_cleanup_proposal_v401.json) identifies only
226explicit `vllm`, `triton` and `cuda` generated cache directories,35.95GiB,
under this goal's closed experiment directories. No live Docker mount overlaps
them at inspection. It excludes models/data, all inference records, trajectories,
patches, grading results, diagnostic inputs/results, workspaces, dedicated compiler
seeds and the witnessed pip seed. Following code checkpoint1795f0db290, the user
explicitly approved this list. [V419 execution](cache_cleanup_execution_v419.json)
rechecks live mount exclusion and all226literal paths/inodes, then removes only
those directories through91narrow writable cache-parent mounts. The CPU-only,
network-disabled container takes10.58seconds and reclaims38,603,735,040bytes
(35.95GiB). Models/data, workspaces, records, results and both seeds remain.

[Post-cleanup admission](post_cleanup_admission_v420.json) still fails:
54.72GiB free versus64GiB required. All690V402source pins validate and the
screen remains unqueued. Read-only accounting of the56previously excluded
FlashInfer/Inductor cache directories finds only0.027GiB, so these cannot close
the remaining9.29GiB gap; no further deletion is authorized or executed. Both
the64GiB startup and16GiB runtime guards remain. Reclaimed headroom alone does
not guarantee that a full workload fits.
