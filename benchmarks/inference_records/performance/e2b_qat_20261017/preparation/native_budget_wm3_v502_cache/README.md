# Current P32768 budget saturation

The [current-run audit](scheduled_budget.json) conserves every original per-GPU
lower/upper useful FLOP total, prefill/sample count and fully contained step.
The exact native identity remains `queries + non_useful_scheduled_queries =
admitted tokens`; unused slots earn no useful work. Original source hashes and
the byte-verified passing12-test accounting receipt are unchanged and reused,
with no test rerun or model/GPU execution.

| Physical GPU | Fully contained steps at32768cap | Share of useful FLOPs in those steps |
| --- | ---: | ---: |
| 0 /5090 | 1/1172 | 1.53% |
| 1 /5090 | 5/1087 | 7.75% |
| 2 /4090 | 17/533 | 22.43% |
| 3 /4090 | 5/573 | 7.07% |
| 4 /4090 | 5/574 | 7.21% |
| 5 /5090 | 2/1176 | 3.35% |

Across all six GPUs,35cap-bound steps carry8.3475%of fully contained useful
FLOPs. This is much less saturation than the earlier P8192cohort, and the
effect is concentrated on GPU2. A larger token budget therefore has a narrower
observed target and does not directly address the three5090s' lower MFU.

These are useful-work strata, not removable GPU-time fractions or a speedup
bound. Saved CPU interval unions overlap and cannot be added as GPU phase
time. Larger native profile allocations could shrink KV capacity; running
requests can consume admission headroom. This audit establishes neither a
safe larger budget nor a predicted performance gain and admits no GPU job.

The shared workspace already has the distinct native P32768/graph640/.97KV/
watermark.03screen V583running. It tests graph coverage with admission headroom
and retains all original error/quality guards. It must receive its own strict
closure; its live state is not a performance result. This audit does not start
a duplicate screen, alter that job or change task weighting.
