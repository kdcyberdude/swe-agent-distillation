# Original paired quality outcomes by rank and stopping pattern

The CPU diagnostic exits successfully in 0.52 seconds on one idle-priority CPU
under a 256 MiB address-space limit. It verifies the original reference and
candidate output hashes, identical requests/checkpoints/routing, generated-token
identity flags and all original benchmark gain/loss totals. No inference or
grading is repeated. The original zero-margin verdict remains **inconclusive**.

| Rank | Gained | Lost | Net correct |
| --- | ---: | ---: | ---: |
| 0 | 5 | 5 | 0 |
| 1 | 4 | 3 | +1 |
| 2 | 4 | 2 | +2 |
| 3 | 4 | 9 | −5 |
| 4 | 4 | 8 | −4 |
| 5 | 5 | 4 | +1 |
| All | 26 | 31 | −5 |

Of the 31 losses, 25 change from a reference natural stop to candidate length
termination, one is length-limited in both runs, and five stop naturally in both.
Of the 26 gains, 15 change from reference length termination to candidate natural
stop and 11 stop naturally in both. The median first token difference is 110 for
losses and 133.5 for gains; the changes precede termination. All 57 changed grades
have different generated token sequences. All 860 pairs with identical tokens
have identical grades.

These patterns identify stopping-sensitive outcomes within the original fixed
caps. They do not isolate a kernel effect, establish an architecture effect or
distinguish arithmetic changes from native serving variability. Altering caps
would change the experiment and would not repair its original verdict. No
selected-case quality test, new confidence interval, regrading, repeated-run
independent-item count or quality promotion is introduced.

See the [complete diagnostic](quality_patterns.json), [bounded CPU receipt](CPU_receipt.json),
and [source](../audit_quality_patterns_v502_cache.py). The original 1,501-item
scores, simultaneous intervals, zero margin and all failures remain preserved.
