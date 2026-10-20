# Mixed and zero-query metadata pass independent numerics

Both43-pinGPUjobs complete with exit0 and no timeout/resource violation after
14.612506s onSM120and16.694050s onSM89. The47-pinindependentCPUclosure completes
with exit0 after13.850286s. Both new cases pass on each architecture:64contexts
with mixed1..3queries, and128metadata slots with64activeq3contexts/64zeros.
Every represented-BF16output/error metric rederives from fresh complete-KVCPUFP64;
whole outputs are finite and each backend's eager/graph output words agree.

The eight generated output files independently hash-match the CPUreadout while
original tensor bytes and permissions remain intact. The52-fileCPUarchive
contains654,116bytes. See[closed_operations_v502_cache.json](closed_operations_v502_cache.json)
and[complete_operation_retention.json](complete_operation_retention.json).

This numerical-only extension records no timings. Its empty ratios and false
speed-gate fields mean unmeasured speed, not a numerical failure. The parent
three-query timings and their positive/negative context-count decisions are
unchanged. All11numerical cases now pass across the parent and this extension;
no additional count, architecture or serving policy is qualified for speed.

Current server request occupancy is commonly around111–121requests per rank;
sampled running-request counts are not attention-call metadata. The current
independently closed node trace also has several distinct 2Dgraph geometries.
Resolve actual capture metadata before assuming a guard measured only at
64/80/128will cover the dominant runtime shapes. A combined-model branch and
committed-position witness remains required. No model/serving job, new MFU,
task-quality, sustained or whole-job qualification is admitted.
