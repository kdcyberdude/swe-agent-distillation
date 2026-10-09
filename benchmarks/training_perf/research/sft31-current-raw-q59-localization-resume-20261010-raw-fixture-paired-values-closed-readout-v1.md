# Large SFT: retained native/raw boundary comparison

The raw-only original warmup/reset/update1 capture closed C0 at
01:42:35 IST on10 October2026. The existing native capture was reused.
Actual source, six GPU leases, checkpoint, initial220 adapters, Adam-step1,
observer restoration and artifact/header gates passed. Capture timing is
instrumented and supplies no new training-speed qualification.

The separately admitted CPU43 value reader closed C0 at01:51:36 IST in2.02s,
reading996,815,776B exactly once with a1GiB hard cap. It independently checked
both complete payload hashes, all28 tensor digests and finite BF16 values.
Peak process RSS was130,236KiB. It performed no contractions or GPU work.

All16 forward observations (W/X/A/h/base output) and all six first-chunk
gradient observations match exactly. Differences occur in the tail201 rows:

| Incoming gradient | Changed BF16 coordinates | Changed rows | Relative L2 |
| --- | ---: | ---: | ---: |
| Layer59 q-projection | 10 /3,293,184 | 8 | 0.000008517 |
| Layer58 q-projection | 17,602 /1,646,592 | 14 | 0.001422866 |

Base and LoRA incoming gradients have the same relative differences; the
LoRA incoming gradient already includes the original scaling. The frozen input
VJP receives differing tail inputs, while the earlier common-input VJP replay
was exact. Layer59's first1024 gradient is zero; its relative L2 stays unknown.

This locates an observed backward difference before the frozen projection VJP.
It does not establish a faulty operator or explain the terminal quality result.
Retained native runs also vary and use different observer contexts. The raw
pilot remains rejected; numerical, quality, performance and hardware-limit
promotion remain false.

Machine evidence: `raw-fixture-readout-result-v1.json` and
`raw-fixture-paired-values-result-v1.json` under this file's shared q59 prefix;
the full CPU receipt is under
`benchmarks/results/training_perf/sft31_raw_native_paired_boundary_values_CPU_resume_20261010_v1/receipt.json`.
