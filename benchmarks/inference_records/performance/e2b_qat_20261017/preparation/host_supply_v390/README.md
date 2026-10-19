# Supplied load and host memory in the closed MTP4 runs

The [source-bound analysis](report.json) reads the original measured120second
windows without new inference. The best V312 run has per-engine median running
requests of69.5,76.5,65.5,52,61and41 against a128-sequence ceiling. Waiting
medians are zero; short maxima reach4–10requests. No interior preemption
counter increases occur. P95KV usage is20–32% on the5090s and47–56% on the4090s.
These observations justify investigating supplied concurrency and task/tool
latency before another projection-copy variant; they do not predict a larger
batch's throughput or worst-case32Kcapacity.

V312 has sample-median89.86GiB anonymous memory,85.88GiB file memory and5.44GiB
kernel memory. File memory includes9.56GiB dirty pages and0.205GiB shmem;
it is not all freely reclaimable. The later V331200GiB-cap run has105.67GiB
anonymous,66.29GiB file and4.52GiB kernel memory. Summed serving RSS is also
retained by process role, but double-counts shared pages. Neither measurement
isolates per-actor memory, and changing concurrency requires its own bound.

The analysis preserves raw host/metrics/window hashes and all native cache-info
labels. Cache-info is reported metadata rather than an independent physical
capacity measurement. Summaries are sample distributions, not time-weighted
integrals. Source data is unchanged. No new GPU run, quality or MFU claim is
made, and the >50% sustained goal remains open.
