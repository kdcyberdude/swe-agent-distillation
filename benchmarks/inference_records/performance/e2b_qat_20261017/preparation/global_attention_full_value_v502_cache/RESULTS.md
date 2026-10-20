# Full-value M64/K16: numerically passes, performance rejected

The [independent closure](closed_operations_v502_cache.json) rederives all four
original near32K represented-BF16/FP64 cases on both architectures. Fresh/saved
FP64 agrees; unchanged representation/native RMS limits, causal/page/NaN cases,
full-output finite checks and own graph/eager word identity pass. All45GPU pins
per architecture and48CPU pins verify. The numerical CPU audit exits0 without
timeout or resource violation in22.083562s.

| QualifiedM32 /full-valueM64 graph GPU-time ratio | Range over both shapes and cache states |
| --- | ---: |
| PhysicalGPU0 /5090 | 0.538029–0.548025 |
| PhysicalGPU2 /4090 | 0.644705–0.646683 |

Ratios below1mean the candidate is slower. It takes about1.82–1.86times the
M32time on5090and1.55times on4090. Both fail the predeclared1.10minimum across
both shapes and cache states, so this implementation is rejected on both
architectures. The serving configuration keeps its qualifiedM32policy. No model
witness, actor campaign or further tile sweep is admitted by this outcome.

Both original operations exit0 without timeout/resource violation after
34.221197/36.180635s. Each uses its declared singleGPU UUID,4CPU/24GiBqueue/
22GiBDocker/12GiBdevice bound. The comparison retains original four31Kcontexts
with2048tail queries and eight31Kcontexts with1024tail queries, each8192queries;
ten rotated graph/eager timings cover warm and256MiB-evicted cache states.
These repeated represented values in disjoint pages are component inputs, not
independent quality tasks or sustained inference.

The preceding [CPU compile closure](closed_compile.json) verifies17pins and all
four target specializations. Full-valueM64/K16/8warp/1stage fits98,304shared bytes
onSM89andSM120, below101,376. Unlike the rejected value split, it retains one
fullQK/softmax computation per output tile. Fitting and removing duplicateQK
proved insufficient for a speed gain. The timings do not isolate the cause.

[Static binary inspection](offline_binary_resources.json) finds239registers and
zero declared stack for the offline5090candidate, versus255registers/168stack
bytes for its control;4090uses255registers for both. These are exact retained
offline cubins for the CPU binding, not proven serving specializations or
measurements of spill traffic, occupancy or the cause of the regression.

The [complete retention check](complete_operation_retention.json) verifies both
GPU archives and all eight generated output artifacts, and retains the complete
50-file CPU job. Raw sampled tensors and originalQKV remain onAlex with hashes.
The original host readback attempt could not open root-owned output tensors;
its exact source and [failure](original_host_readback_failure.json) remain.
A1CPU/512MiB, GPU-hidden, read-only/no-network container independently rehashes
the generated outputs without changing their bytes or permissions; its
[readback](raw_output_readback.json) agrees with the pinned numerical audit.

This adds no MFU, prefill/generation, whole-serving power/bandwidth, uniform32K,
600s/all-ten-minute or task-quality qualification. The best audited120s actor
screen remains46.598934–46.972479%; the original quality comparison stays
inconclusive and the>50% goal remains active.
