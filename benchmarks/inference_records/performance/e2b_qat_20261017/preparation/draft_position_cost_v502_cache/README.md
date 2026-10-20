# Actual late-position acceptance in the four-draft control

The bounded [audit](../audit_draft_positions_v502_cache.py) verifies the original
248,406,780-byte server-counter file against the closed V583 hardware manifest,
checks all 42 speculative series for finite monotonic samples, and reproduces
the independently closed aggregate counters on every rank. Each rank's four
position deltas sum exactly to its native accepted-token delta and obey the
original prefix ordering. See [native_positions.json](native_positions.json).

Over the actual sampled counter interval inside the fixed 120-second window,
596,045 draft events accepted 450,148 / 364,437 / 311,235 / 275,883 tokens at
positions one through four. The last two positions supply **41.89% of native
accepted drafts**. They are a substantial contribution, so reducing depth is a
cost/acceptance tradeoff whose direction must be measured. There is no free
gain implied by removing them.

These native counters precede stop/length trimming. They are neither committed
output tokens nor useful FLOPs. They do not measure target verification or
draft service time, and retaining their first two positions is not a valid
counterfactual for a different dynamic MTP2 execution. The already admitted
MTP2 screen preserves the existing work/error/quality gates and must close
independently. No new GPU work, speedup, quality verdict or MFU promotion follows
from this read-only analysis.
