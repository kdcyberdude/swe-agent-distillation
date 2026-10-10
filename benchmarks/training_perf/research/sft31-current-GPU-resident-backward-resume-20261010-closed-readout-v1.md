# Direct GPU gradient-return operation readout

Reviewed 2026-10-10T01:51:29.027169+00:00. Large SFT only.

Both fresh card screens completed C0 with eight complete forward/backward calls each. All16 Y/gQ/gK/gV paired and repeat outputs per card are byte-identical and finite. Actual protected source archives, expanded queue command, card UUID, inherited lease guards, caps, strict flags/class restoration and allocator cleanup passed. No new references or FP64 contractions.

| Card | Case | Staged / CUDA profiled backward, ms | Copy events |
| --- | --- | --- | --- |
| GPU3 SM89 | local | 118.500 / 57.813 | 30 / 24 |
| GPU3 SM89 | global | 151.581 / 103.705 | 30 / 24 |
| GPU0 SM120 | local | 96.440 / 49.794 | 30 / 24 |
| GPU0 SM120 | global | 130.659 / 94.647 | 30 / 24 |

These ordered, individually profiled operation clocks are diagnostic. The first local control starts at210–225MHz while its candidate starts at2595–2655MHz. Warm clocks, allocation/cache order and profiling prevent a controlled throughput or energy claim. Copy-event reduction is supporting evidence; no PCIe wire bandwidth is measured.

The source change preserves reverse FP32 GPU additions, native forward and the return helper, while omitting completed-gradient CPU staging. K/V BF16 conversion therefore occurs on CUDA, which is a new arithmetic cohort. Exact represented-fixture matches do not resolve the older absolute-reference and zero-row errors, establish full-model numerical qualification, or inherit an endpoint pilot.

Next: the private original-six-update training packet with unchanged batches, CPU24/math4 and all GPUs0–5. Preserve its state/gradient diagnostics, finite checks and separate loop/whole-job energy scopes. A larger packed-layer sharding route remains source-only until actual checkpoint/recompute/VJP ordering and CUDA lifetime are bound.

Machine-readable actual closures:

- `sft31-current-GPU-resident-backward-resume-20261010-closed-readout-v1.json`
- `sft31-current-GPU-resident-backward-resume-20261010-closed-readout-sm120-v1.json`
