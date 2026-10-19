# Exact native MTP cost and fusion source review

This is a CPU-only source investigation following the independently closed
near32K attention counters. No model, server setting, draft depth or committed
position guard changes. The source files come from the same immutable native
container image used by the existing witnesses, without network or GPU access.
Their complete bytes, licenses, extraction commands and SHA256 values remain
retained. The Gemma4 speculator hash matches the original MTP worker's required
`9991210d…` digest.

Gemma4 MTP runs all four assistant decoder layers for each proposed token.
Its represented assistant configuration has hidden size 256, four query heads,
one KV head and three sliding plus one full-attention layer. The config hash
matches the original six-file assistant witness. Its attention reads target KV
and does not advance draft positions between speculative steps. The native
autoregressive base generates the first proposal, then loops over the remaining
steps; increasing depth adds assistant execution as well as target verification.

The native `_configure_fused_multi_step_decode` method already selects fusion
when draft positions stay fixed. The [CPU source proof](CPU_source_review.json)
executes that exact extracted method at 1/2/4/8 steps: one step selects false,
and 2/4/8 select true. This proves the source selection under the Gemma4
condition, not that a particular running engine captured or replayed FULL
graphs. Implementing the same host-loop fusion again has no current justification.

The existing local compatibility, committed-position and ADK entry guards
admit two or four drafts. A generic native loop is insufficient evidence for an
eight-draft engine, its stop/acceptance accounting or performance. Those guards
remain unchanged. Before any deeper-draft screen, measure actual proposer and
target phase costs, graph mode and committed outputs on the native four-draft
path. Rejected proposals and extra draft work must not earn useful MFU credit.

The official [MTP guide](https://docs.vllm.ai/en/v0.30.0/features/speculative_decoding/mtp/)
and [speculation overview](https://docs.vllm.ai/en/v0.30.0/features/speculative_decoding/)
are mechanism references. They do not establish a gain for our configuration;
the latter also distinguishes algorithmic losslessness from numerical and
batch-dependent variation. Original standard verification, target arithmetic
and the zero-loss quality contract remain binding.

The review closes a redundant-fusion lead and avoids treating extra drafts as
free KV reuse. It establishes no new native depth compatibility, throughput,
power/bandwidth, task accuracy or sustained useful MFU result. The >50% goal
remains active.
