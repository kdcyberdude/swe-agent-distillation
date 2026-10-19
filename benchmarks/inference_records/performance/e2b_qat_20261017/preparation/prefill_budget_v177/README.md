# M32 prefill contribution to the original profile — V177

The measured 1.55–1.58x global-prefill operation gain is a small part of the
remaining path to sustained >50% useful MFU. Re-reading all six original V40
GPU traces identifies wide-head 2D attention as 9.1–26.1% of summed kernel
duration. Applying the best observed V159 operation ratio to every kernel in
that superset yields only 1.035–1.103x in a serial, fixed-work kernel model.
This is an optimistic scenario for those recorded kernels, not a measured
whole-job speedup, MFU result, or bound on other workload mixes.

| Physical GPU | Model | Wide-head 2D share of kernel duration | Serial kernel speedup scenario |
| --- | --- | ---: | ---: |
| 0 | RTX 5090 | 15.66% | 1.061x |
| 1 | RTX 5090 | 11.54% | 1.044x |
| 2 | RTX 4090 | 26.12% | 1.103x |
| 3 | RTX 4090 | 20.54% | 1.079x |
| 4 | RTX 4090 | 19.72% | 1.076x |
| 5 | RTX 5090 | 9.10% | 1.035x |

The calculation is `1 / (1 - f + f / s)`, where `f` is the affected fraction
and `s` is the operation speedup. Even applying that ratio to all attention,
including work the candidate does not modify, yields only 1.196–1.240x in
this model. No weighted six-GPU throughput claim follows from these separate
short profiler spans.

The analysis verifies each original compressed trace SHA-256, then reconciles
kernel counts, total durations, and attention duration against the original
readout. Native external-ID CPU shape records identify 256/512 head sizes;
resource signatures transfer that identification to matching GPU events.
Launch grid Z=1 identifies the 2D kernels. Per-request maximum query lengths
are absent, so all wide-head 2D work is an upper envelope of the M32 policy's
eligible work, not an exact count of calls meeting its >=64-query guard.
The V159 ratios came from different controlled 31K inputs. Using them for
every recorded shape is an assumption, not a verified performance result.

V40 is an older profiled 120-second run with 22.0804–22.1856% useful MFU;
the current local2D policy differs. Host waits, overlap, scheduling, request
mix, KV occupancy, power and thermal effects are not modeled. The saved
launch-gap attribution remains a stronger reason to investigate how work
reaches the GPUs alongside projection kernels. M32 remains a bounded
candidate requiring mixed-shape, native-model and quality validation; it
cannot be promoted from this arithmetic exercise.

No model, scheduler, numerical tolerance, sampling policy, or benchmark
configuration changed. The queued mixed-query probes remain paused. The
full goal still requires a clean 600-second post-warmup interval above 50%
useful MFU, all ten minute windows, prefill and generation rates, board
power/energy, DRAM/PCIe counters, and matched accuracy qualification.

Run `analyze.py` on one CPU to reproduce [readout.json](readout.json).
All six source traces and original operation receipts passed verification.
This is meaningful offline evidence while hardware qualification is blocked;
no new GPU execution or achieved MFU improvement is claimed.

The workstation rebooted at 16:24 IST, and the user confirmed no hardware or
settings changes. Firmware8B2QJXD7 persisted on the affected SSD; root firmware
and SMART error/shutdown counters remained unchanged. The new boot also
surfaced a previous-boot firmware error record, separately preserved in
[V178](../boot_error_audit_v178/README.md). Queue dispatch remains paused.
