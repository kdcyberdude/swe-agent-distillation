# Full-value KV16 attention: measured rejection

Both GPU590 attempts and CPU591 independent closure exit0. All original numerical cases pass on both architectures; the speed gate fails on both. Seven unchanged adversarial CPU audit regressions pass.

- sm120: M32/candidate graph ratios 0.540017–0.548959; candidate time 1.822–1.852times M32. All45GPU source pins verified.
- sm89: M32/candidate graph ratios 0.644551–0.646271; candidate time 1.547–1.551times M32. All45GPU source pins verified.

The complete native kernel body and original BF16/FP64 budgets remain. Saved sampled errors and medians are independently recomputed; full-output finite/own graph-eager words remain source-backed GPU assertions. Raw sampled tensors remain on Alex with manifests. No serving integration, model quality or MFU promotion. Shared-memory fit did not predict speed.
