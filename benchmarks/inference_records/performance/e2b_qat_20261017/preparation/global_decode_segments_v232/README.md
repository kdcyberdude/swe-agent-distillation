# Native global decode segment screen

Both bounded jobs close successfully in17.54s/16.64s on5090/4090. All represented
BF16-input FP64 gates pass for the native16 and predeclared4/8/32-segment cases,
in eager and CUDA-graph modes, at64/128 independent contexts. The64 original
query rows span context lengths1–31,485;128 duplicates those rows into physically
separate KV pages. This does not claim numerical coverage of every query row.
Native attention/reduction source, masks, scale, BF16 output and FP32 scratch
remain unchanged. Peak reserved memory is6.162GiB on both architectures.

| GPU | Batch | Native16 cold graph ms | Best tested cold segment count | Native/best ratio |
| --- | ---: | ---: | ---: | ---: |
| 5090 | 64 | 1.34715 | 32 | 1.01298 |
| 5090 | 128 | 2.59832 | 16 | 1.00000 |
| 4090 | 64 | 2.34688 | 4 | 1.00135 |
| 4090 | 128 | 4.60237 | 8 | 1.00889 |

Each timing uses ten repetitions, alternating candidate order, with256MiB
cache eviction. Warm/eager results remain in the raw records. The small,
inconsistent operation gains do not warrant model integration. Keep native16;
no task accuracy, ADK throughput, energy or MFU improvement is established.
The [closed audit](closed_audit.json) binds both architectures and retains
all queue/source/results records, including sampled output bytes. Initial host
retention hit root-owned0600 safetensors; its failed closer/source remain.
A bounded read-only Docker copy then verified each output's exact SHA and size.
