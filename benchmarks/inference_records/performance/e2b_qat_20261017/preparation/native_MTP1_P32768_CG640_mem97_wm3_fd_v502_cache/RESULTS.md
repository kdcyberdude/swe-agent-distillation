# Native one-draft screen does not improve the frontier

The GPU controller exits 0 after 855.3615 seconds. Its independent CPU closure
exits 0 after 47.5947 seconds and verifies 1,084 GPU source pins, 21 hardware
artifacts, all-six APC, native-one caller/runtime witnesses and the original
six-rank useful-work conservation. Full-campaign preemptions, context failures
and task errors are zero. This is a valid short screen.

Over 120 measured seconds after 480 seconds of warmup:

| Metric | One draft |
| --- | ---: |
| Native-step useful MFU | 45.3033–45.6424% |
| Native-step uncached prefill | 90,690.14 tokens/s |
| Native-step sampled output | 15,383.43 tokens/s |
| Completed-call uncached prefill | 63,484.61 tokens/s |
| Completed-call generated output | 5,590.48 tokens/s |
| Six-board mean power | 2,761.86 W |
| Observed power integral | 331,423.29 J |
| Aggregate DRAM read/write | 2,194.47 / 526.05 GB/s |

Native-step rates include unfinished calls and actual committed logical work;
completed-call rates have a different boundary estimand. Same-window per-GPU
PCIe and DRAM observations remain in the closed audit. Actual prompts span
851–29,232 tokens under the unchanged combined 32,768-token ceiling. This is
not uniform useful 32K occupancy.

The former two-draft performance frontier is 48.6593–48.9479%. Dynamic task
trajectories and cache reuse differ, so these separate runs do not establish a
causal equivalent-work speedup or an energy-to-quality saving. APC stays enabled;
its 98 interior scrapes observe a 48.08% token hit rate, rather than a request
hit rate or an exact full-window total. Host use averages 23.29 cores without
CPU throttling and peaks at 149.65 GiB.

The prospectively prepared expensive MTP1 quality pair is not admitted. The
separate full quality audit rejects the two-draft frontier's GSM8K score of
1,077 against the original 1,088 floor. Its other benchmark improvements and
the observed native repeat never lower or replace the original reference.
One-draft numerical/model witnesses do not establish its frozen-corpus quality.

All 1,666 completed/partial attempts and 3,332 snapshots are retained and
payload-verified. Git byte verification is recorded separately after commit.
The initial Git inventory check caught one ignored duplicate source ZIP; its
exact frozen bytes and a scoped allowlist are added explicitly. The failed
check remains retained, and every original manifest entry is still required.
No continuous 600-second/all-ten-minute result above 50%, full task-quality or
equivalent-quality whole-job cost qualification follows. The goal remains active.
