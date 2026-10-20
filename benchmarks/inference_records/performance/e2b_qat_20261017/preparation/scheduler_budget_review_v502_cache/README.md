# Check scheduler-cap evidence before another budget screen

This CPU-only analysis independently hashes all twelve original native ledgers
and reconciles each rank's step count, capped-step count, useful FLOPs, prefill
tokens and sampled tokens with its closed audit. It changes no runtime source
or serving configuration.

The two-draft control reaches its 32,768-token scheduler cap in 16 of 6,991
fully contained steps. Two ranks never reach it. The one-draft screen reaches
it in 19 of 8,800 steps. Rare steps can be expensive: their per-rank enclosing
interval unions span 0–8.00% of wall time for two drafts and 0–9.77% for one.
Those intervals include observation and queue waits, overlap other steps, and
are not measured kernel time or recoverable wall time. Step counts alone would
understate the possible importance of a large prefill.

These observations do not establish queued prefill availability, a larger
budget's KV/activation cost, or a causal gain. They do not justify a blind
48K/64K-budget GPU screen. Keep the current budget until a specific packing
or supply hypothesis has stronger evidence. No larger-budget job is admitted.
The two-draft frozen GSM8K failure remains; a throughput change cannot qualify
that candidate's quality or replace the original reference.
