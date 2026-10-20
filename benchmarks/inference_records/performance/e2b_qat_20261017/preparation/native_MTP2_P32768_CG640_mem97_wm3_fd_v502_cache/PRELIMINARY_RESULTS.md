# Terminal MTP2 screen; independent audit pending

The original six-GPU job completed with exit zero, no timeout or resource
violation, in 864.061696 seconds. The retained [runner receipt](runner_terminal/receipt.json),
[measurement](runner_terminal/measurement.json) and
[native entry binding](runner_terminal/native_entry_binding.json) preserve the
original result. Its 480-second warm-up and fixed 120-second measurement were
not extended or selected after observing results.

The runner reports valid native-step accounting with no invalid requests,
campaign error, observed context failures or observed task errors. These are
initial runner checks. The original strict independent audit is registered as
`adk-e2b-qat-current-MTP2-closure-CPU-20261020-v502-cache`, with 1,050 verified
source pins; it remains behind the existing live SFT performance barrier.
Do not promote this candidate before that closure verifies all original
full-campaign, source, hardware, retention and work-conservation gates.

| Same 120-second interval | Preliminary runner result |
| --- | ---: |
| Native-step useful BF16-reference MFU | 48.6593–48.9479% |
| Native-step uncached prefill | 97,215.875 tokens/s |
| Native-step sampled output | 16,408.200 tokens/s |
| Summed six-board mean power | 2,943.238 W |
| Observed six-board power integral | 353,188.589 J |
| Aggregate DRAM read / write | 2,123.614 / 599.541 GB/s |

All six DRAM/PCIe coverage checks and observed board-power coverage pass in
the runner. Per-board PCIe hardware percentages and independent NVML KB/s
retain their original units in the measurement. These are six-board energy
observations, excluding host energy and any equivalent-quality job-cost claim.

The native-step minute bounds are 48.4440–49.2892% and 48.3376–49.1436%.
Neither minute nor the overall lower bound exceeds 50%. Completed-call rates
are separately 68,318.808 prefill and 5,448.267 generated tokens/s; their broad
call-boundary FLOP bounds must not replace native-step MFU. Actual contained-call
prompts span 792–30,415 tokens under the unchanged 32,768 combined-token ceiling.
This does not establish a uniform full-32K workload.

The runner's native-step bound is higher than the fully closed four-draft
control's 47.5678–47.7777%, with higher prefill and slightly lower sampled-output
rate. Dynamic trajectories and work mix differ, so this is neither a causal
speedup estimate nor a new qualified best. Current-policy eager MTP2 composition
witnesses remain separate from full task-quality evidence. Population quality,
continuous 600 seconds with all ten minute bounds above 50%, and matched
equivalent-quality whole-job time/energy remain unverified. The goal remains
active.
