# Next bounded 31B attention decision

Keep the singleton screen and all historical strict failures. The next cheap question is whether centering value differences before the incoming-gradient dot product reduces multi-key cancellation on the existing fixed query rows.

Use one common explicit FP32 score/probability tensor for an uncentered control and a centered candidate. The candidate computes `h_i = gO·(V_i−Vpivot)` before multiplication, then `dS_i = P_i(h_i−ΣP_jh_j)` and `dQ = dS@K`. The pivot is the first largest allowed probability, with no token/head/feature exceptions. This approximates the original normalized softmax mathematical derivative; it does not claim bit or finite-probability equivalence to the native `delta = gO·roundedY` path. For an exact represented-probability algebra, the `c(1−ΣP)` correction is required. A later key-centering arm would also need `Kpivot·ΣdS` restored.

Reuse all original FP64 rows, heads, features and strict budgets unchanged. Freeze source, probability contract, output boundary and both arms before any new errors. Two-repeat bytes and finite checks remain separate from accuracy. This is a sampled query-gradient screen; complete key/value accuracy and training promotion remain unavailable.

One head and at most four query rows keep centered-value scratch below 17MiB for T2047. Both cases need approximately 4.63GF32FLOPs per three-contraction arm, excluding normalization, copies and launches. A proposed one-card lease is 4GiB GPU, 8GiB host RAM, two inherited CPU threads and 180s; no speed inference under concurrent recipes.

A full key-gradient reference requires all queries and every causal key to reconstruct each normalizer and weighted incoming-gradient dot product. At T2047 the score and dP dots alone cost approximately 274.6GF64FLOPs across all heads, before reductions. Freeze a streaming full-query selected-key reference only after this cheaper cancellation probe warrants it. No new GPU work is dispatched by this packet.
