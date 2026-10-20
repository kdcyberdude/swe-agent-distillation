# Current MTP2 policy fails frozen GSM8K score gate

Full1501-case generation exits0 in226.059s, with55.267s reported inside the functional campaign. The original source-pinned corpus, routing, T0/seed42, natural caps, QAT weights and grader remain unchanged. Actual metrics verify APC enabled on all six engines. This is the one predeclared candidate evaluation; no retry-until-pass or lower reference follows. Independent CPU705is queued; runner totals below are not yet the independent closed verdict.

|Benchmark|Original correct|MTP2 correct|Delta,pp|Paired95%interval,pp|Simultaneous95%interval,pp|
|---|---:|---:|---:|---|---|
|gsm8k|1088/1319|1077/1319|-0.833965|[-1.862239, 0.182635]|[-2.100616, 0.415472]|
|humaneval|115/164|119/164|2.439024|[-1.559502, 6.482447]|[-2.480941, 7.422902]|
|retrieval|18/18|18/18|0.000000|[-17.587922, 17.587922]|[-24.150291, 24.150291]|

GSM8K1077is below the original1088, so the selected finite-benchmark rule fails. HumanEval gains and retrieval ties cannot offset another benchmark's loss. The paired intervals retain the original population uncertainty; this point failure does not identify a cause or prove a population loss.

The historical native API6/B128 control scored1087GSM/118HumanEval/18retrieval; the earlier fullMTP4policy scored1081/117/18. Those different configurations and times do not isolate an MTP2effect. The corrected fresh native A/A control is queued after an original zero-model cache-setup failure. It cannot replace or lower the original1088/115/18reference.

The48.6593–48.9479%short MFU frontier remains performance-only and is not a quality-preserving configuration under this result. No continuous600s/all-ten-minute>50%, ADK task-quality, equivalent-quality time/energy or overall goal qualification. The native host waiter has separately passed22transport controls and an actual768-client idle snapshot at0.070171GiBPSS; that memory result neither repairs this score regression nor proves an inference speedup.
