# Exact-prefix grouping feasibility — 9 November 2026

The old dataset sampled eight action positions per trace, plus native-compaction continuations and summary examples. Its converter omitted explicit teacher reasoning fields. The replacement preserves available reasoning and supervises every eligible action. It has 82,738 examples rather than 25,088 (3.30x), with average sequence length about 8,726 rather than 6,558 tokens (1.33x). The product explains 721,938,625 versus 164,517,118 sequence tokens per epoch (4.39x). Corpus admission and compaction outcomes also differ; the length increase must not be attributed entirely to reasoning.

The current suffix-only representation repeats the full actor prefix for each decision. Multi-turn grouping can keep a single copy of compatible history and supervise several original assistant spans in that same causal sequence. Native compaction breaks prefix extension; summary examples remain separate.

## Full CPU audit

Every one of the 2,280 admitted training traces was checked. All five teachers and ten families are represented. Every merged example was at most 32,768 tokens. Each original sequence was verified to be an exact token prefix of its proposed merged sequence; target spans never overlap and every original target remains supervised exactly once.

- Original: 82,738 sequences; 721,938,625 processed tokens; 29,118,667 target tokens.
- At most four decisions per compatible group: 30,124 sequences; 277,349,314 processed tokens, 61.58% less; all 29,118,667 targets retained.
- At most eight: 22,412 sequences; 209,748,418 tokens, 70.95% less; all targets retained.
- All compatible consecutive decisions until a context/compaction break: 18,612 sequences; 171,435,723 tokens, 76.25% less; all targets retained.

These are data representation counts, not measured GPU speedups. The current trainer only accepts a contiguous final target suffix. A new version must accept multiple supervised spans and preserve reasoning/tool-call labels while masking system, task, prior-only context, and tool observations. This does not require regenerating summaries, changing the competition compactor, or deleting trace information.

## Recommended implementation order

Start with four-decision groups, accounting effective batches in original decisions or supervised tokens rather than silently treating four larger groups as the old batch of four. Compare packed versus separate masked loss and every adapter gradient at identical weights, within justified floating-point tolerances. Retain exact-context, mask, capacity, source and holdout checks. Then measure wall time and peak memory on the actual GPU and compare short matched held-out learning controls. Larger groups are a later candidate because they change batch composition more.

Keep original validation windows fixed for comparisons. Preserve current checkpoint and optimizer evidence; any switch needs an explicitly versioned migration or new run identity. Token identity alone does not establish identical optimization or quality. No active training file, dataset, optimizer or GPU process was changed by this audit.

Reference: Hugging Face TRL documents conversational training with assistant-only loss: https://huggingface.co/docs/trl/sft_trainer . Ordinary packing of unrelated examples does not itself deduplicate shared prefixes. The measured optimization is exact-prefix grouping within each existing trace.

Machine-readable details and per-trace source hashes: prefix-overlap-full-audit.json. Reproducible CPU check: prefix-overlap-full-audit.py.
