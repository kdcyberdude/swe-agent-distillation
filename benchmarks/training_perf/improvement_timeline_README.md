# Four-recipe improvement timeline

Open [the simple hardware progress view](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html): four recipe cards show useful model FLOP utilization, GPU memory bandwidth, PCIe read/write bandwidth and average GPU board power on one actual IST time axis. One time selector changes every plot. Hover or click measurements and hardware reference lines for their evidence. Missing measurements stay unknown; nominal hardware capacity is a reference, not a proven workload limit. [Experiment details](../results/training_perf/improvement_timeline_details.html) retain the cohort and quality selectors, performance summary, rejected candidates and activity history. [Machine-readable data](../results/training_perf/improvement_timeline.json) contains both views.

Root's read-only local server provides [the progress dashboard](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html). While this page is visible, it quietly fetches the locally refreshed JSON once a minute and preserves selected views. During an exclusive six-GPU comparison, the watcher defers rebuilding; the displayed snapshot time makes that delay explicit.

The displayed best is specific to the selected cohort, metric and qualification tier. Its step changes at recorded qualification events and remains held until the next improvement. An earned qualification without a retained clock can appear in the summary, but cannot create a dated step or an hours-since-gain claim. Preparation timestamps and filesystem modification times never date experiments.

Large SFT's first active milestone is at least25% weighted average useful MFU
over at least600 continuous productive seconds, including complete updates and
stalls. Short runs remain provisional. A verified ten-minute measurement may
still miss that target or lack training-quality qualification. Point tooltips
retain duration, workload and qualification notes from their source catalog.

Small SFT's AV48 pair has limited single-seed pilot NLL support reused after identical full final state. Its original strict compact numerical failure and original44 quality uncertainty remain visible. Large SFT's hot7 six-update pilot is separate from the historical selected6 cohort that it fails; its strict CPU qualification clock is unrecorded. The selected6 versus mapped8 quality endpoints use different schedules. Their complete queue wall is measured, but their loop-throughput difference is not a matched-update speedup or an observed first crossing of the quality target. GPU board energy excludes CPU, RAM and PSU losses. MFU divides estimated useful model FLOPs by nominal dense BF16 peak; it is not measured instruction utilization.

Both GRPO panels explicitly retain the absence of a qualified complete-cycle result. Fixed ACTING HTTP and learner-only measurements are components. Genuine zero-variance K6 groups preserve the original skip and do not count as optimizer updates. TRAIN20's plotted suffix job retains the earlier earned 0/1; it does not claim a complete K6 wall time.

`improvement_timeline_sources.json` contains the authoritative source catalog and scope/arm mappings, not copied metric values. The builder reads retained JSON metadata only, hashes those bytes, and produces relative clickable links. It does not import Torch/NumPy, read tensors or raw traces, query GPUs, start training, modify queue sources, or send notifications. Future compact paired readouts and earned K6 readouts can be discovered; new large authoritative sources require a catalog entry. Actual launches, failures, resource rejections and CPU audits remain visible even when no performance point qualifies.

Declared current full-VJP and case1 FP64 gQ result schemas are discovered automatically from specific compact worker/readout paths, capped at2MiB per file and128 files per path family. Independent decisions must match the operation metadata SHA and actual receipt before supplying their decision clock. Unknown statuses produce a warning and no inferred qualification or metric. A process C0 with a failed declared numerical gate remains rejected; native failures stay diagnostic. The row-only startup pair is a separate provisional component cohort with both points dated to its actual receipt because arm clocks were not recorded. Its exact six-rank initial state does not establish training numerics, quality or a best-recipe improvement.

The loader-only original cached6 pair has its own warm-checkpoint cohort and fresh control. Each arm uses its SHA-bound child receipt for launch/finish clocks, whole-child time and complete-child board energy; the outer pair and checkpoint-conditioning scopes stay separate. Pilot NLL quality can pass while performance remains provisional because of retained concurrent host work. Such points remain visible but cannot enter a qualified performance line or summary. The [maintenance source checks](../results/training_perf/improvement_timeline-maintenance-v3-source-validation.json) cover this separation and preserve legacy behavior. Actual-pair data and browser checks wait for the controlled comparison to close; no future result is supplied by the catalog entry.

Build once using an allocated CPU, with math threads bounded:

```sh
taskset -c 47 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 120s prlimit --as=1073741824 python3 benchmarks/training_perf/improvement_timeline.py
```

The measured current build takes about 0.6 seconds and peaks around 198 MB RSS. It atomically replaces the two output artifacts. Root coordinates the CPU allocation; do not use this command during an exclusive comparison without that allocation.

Restart the owned quiet watcher after editing Python builder or overview code;
its process imports that code once. Keep the watcher receipt's actual PID and
source hashes current. Source-catalog changes are picked up without a restart.

For quiet refresh, root can start the same command with `--watch --interval 60`, removing the one-shot outer timeout. The watcher checks metadata change signatures, stays silent when unchanged, defers builds while a retained full-six allocation is pending/running or the CPU budget is fully allocated, and checks pause/completion before any build. Its address-space limit remains 1 GiB; it needs a bounded CPU/RAM allocation when a rebuild is allowed. Root started the quiet watcher on CPU47; its [PID/resource receipt](../results/training_perf/improvement_timeline-watcher.json) and [latest data validation](../results/training_perf/improvement_timeline-latest-data-validation.json) are retained. No service or chat automation is installed. When served over HTTP, the browser checks the built JSON once a minute while visible and preserves selected views; the offline file remains a standalone snapshot.

Queue/status and the dispatch record provide dated scheduling context. The two known job-boundary gaps have their own lane and explanation. Recipe captions distinguish dispatched work without a recorded verified gain from no dispatched work; CPU audits are counted separately. Plot whitespace does not prove availability or GPU idleness. The root owns optimization state, hardware-limit conclusions and admissions. The dashboard does not promote a best configuration or mark the four-recipe goal complete.

The independent verifier owns its separate report and screenshots and checks source values, timestamps, qualification separation, evidence paths, shared zoom, all four panels and the summary. Rebuild and rerun that verifier after changing the catalog or rendering logic.
