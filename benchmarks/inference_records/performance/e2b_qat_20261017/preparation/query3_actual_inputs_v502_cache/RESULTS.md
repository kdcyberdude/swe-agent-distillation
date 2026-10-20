# Actual query-3 decode arithmetic, 20 October 2026

Both GPU captures completed successfully. The independent all-context CPU audit
also completed successfully in47.61seconds: every one of120captured contexts,
360queries and all output coordinates passed on each architecture. Native and
candidate use the same represented BF16 Q and valid paged K/V, with fresh CPU
FP64 references and the original causal/scale semantics. The original RMS,
representation-aware outlier and candidate/native thresholds are unchanged.
Full finite outputs, each implementation's eager/graph words, the original
live candidate output, source pins and121response target/cache accounting pass.

These are actual model decode operands with12123..12126valid KV tokens and a
32768combined-token engine ceiling. They do not establish uniform32K work or
cover every model layer, decode call or batch geometry. Original physical K/V
strides are used by the live GPU comparisons; the CPU reference gathers valid
pages from the captured block tables. Unused cache capacity is excluded.

The all-context extension was declared before observing FP64 results. It
includes the original four contexts and covers every M32 alignment residue.
Two failed CPU archival/export attempts remain retained: the first rejected
an oversized raw JSONL before numerical work; the second could not create its
FP64 export directory. Lossless64MiB ledger chunks and an output-only group
permission correction fixed those problems. No GPU capture was repeated and
no numerical, finite, semantic, word or case-selection gate was relaxed.

The earlier375response model witnesses still fail exact token equality on both
architectures. This new arithmetic evidence does not reverse that verdict or
establish benchmark nonregression. Any later diagnostic serving proposal must
explicitly retain the failed token verdict and quality-pending status. Final
quality requires the prospective user-selected frozen-benchmark protocol,
including each original reference score, matched A/A and A/B runs and reported
uncertainty. No serving MFU or end-to-end speedup is measured here.

The raw captures remain on Alex with their original permissions. GPU attempts,
all raw work ledgers, responses, source snapshots, FP64 references, audit reports
and the successful CPU job are retained. See
[all-context audit](closed_actual_inputs_all_v3_v502_cache.json) and
[retention verification](complete_actual_input_retention.json).
