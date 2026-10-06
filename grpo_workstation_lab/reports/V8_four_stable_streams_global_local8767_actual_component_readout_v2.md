# Four stable streams: actual component results

| Scope | Baseline FW + BW mean | Candidate FW + BW | Less elapsed time | Strict FW/dQ/dK/dV bytes |
| --- | ---: | ---: | ---: | --- |
| global8767 | 9.982898 s | 2.780678 s | 72.15% | All B/C/B exact |
| local8767 | 2.256896 s | 0.774665 s | 65.68% | All B/C/B exact |

Both actual ROOT owners ended naturally and both exact leases are closed. Each component ran72 original inner calls with max4 pending; warm33 plus8767 scope ledger is80 submitted/80 ordered drains, four unique stable handles, all four fenced and state cleared. Peak reserved memory stayed below4GiB and owner memory below8GiB.

These are one B/C/B component result each on RTX5090. Stream setup/fencing is excluded from the component timer and will be charged in the full benchmark. No candidate overlap trace or occupancy measurement was taken. Whole six-rank gradients, step/export/resume, 4090 execution and whole elapsed50% target remain pending. Long/unsupported calls retain original V8 and do not inherit32k cached qualification.

This report validates saved JSON/source/terminal/lease links and reuses ROOT raw-output rehash evidence. It does not read or hash actual raw tensor payloads.

Details: [JSON](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/V8_four_stable_streams_global_local8767_actual_component_readout_v2.json)
