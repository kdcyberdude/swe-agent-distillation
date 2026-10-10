All six final-update traces closed with actual source/lease/cleanup joins, all required phases and host-clock brackets. Each trace was hashed and parsed once; terminal/state tensors were not reopened. Timing is diagnostic.

| Rank | Update s | Compute union s | NCCL union s | Copy union s | Attention backward host s |
| --- | ---: | ---: | ---: | ---: | ---: |
|0|11.495|5.878|10.058|1.156|4.725|
|1|11.459|5.749|10.029|1.128|4.597|
|2|11.459|7.147|9.422|1.414|5.250|
|3|11.506|8.627|0.073|1.445|6.629|
|4|11.459|6.010|10.017|0.952|3.992|
|5|11.495|6.601|9.801|1.114|4.932|

Intervals overlap; these columns must not be added. Rank3 has1935 inputtokens on RTX4090, versus1253–1749 on peers. Its NCCL union is only0.073s while peers have9.42–10.06s. This supports a peer-wait/workload imbalance hypothesis, not a wire-bandwidth or calibrated distributed critical-path conclusion.

Prepare same-order GPU partial-gradient accumulation first, then test workload placement and attention/quantized-forward kernels while preserving the objective. Original numerical/quality/performance/stability/bandwidth qualifications remain held. See closed-readout-v1.json for exact pins and receipts.
