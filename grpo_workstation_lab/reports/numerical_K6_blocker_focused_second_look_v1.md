# Independent focused second look: K6 numerical blocker

**The numerical gate remains closed.** The strongest explanation is sequence-shape-dependent learner arithmetic, probably including upstream BF16 projection accumulation or dispatch. The exact operation is unproved; no current evidence supports a complete precision fix.

## What the saved scores establish

CPU reanalysis verified all six replay4 raw hashes and identical score vectors within each hardware group. Exact IDs, action positions and actor scores match across all prefixes.

| Hardware | Full183 mean / max absolute actor error | Midpoint/full shared92 maximum |
| --- | ---: | ---: |
| RTX5090 (0/1/5) | .009919764 / .251600146 | .122906685 |
| RTX4090 (2/3/4) | .010381208 / .231143951 | .229201794 |

Means pass **.02**; maxima fail **.10**. First1/sliding2 prefixes pass, midpoint92/full183 fail.

The clearest discriminator already present is **action49, target179306, hidden position1350** on4090: full score−4.407578945 versus midpoint−4.178377151, a .229201794 shift. Actor score−4.176434994 is only .001942158 from midpoint. Both forwards use an **8-row head batch**, so changing head row count cannot completely explain the failure. On5090 the same action shifts .122906685 while also using8 rows.

Action88 on5090 is different: full/midpoint scores shift .073673964 and their native head batches have8 versus4 rows. A head shape contribution remains possible there. Other residuals persist with little prefix movement:5090 action46 stays about+.148nat from actor; action166 is about−.16984nat on both hardware types. A single cause for every residual is not established.

## What earlier probes do and do not resolve

- **LEARNERSUFFIXV2:** changing only future token values left B/B-repeat/C scores exactly equal on all6 ranks. Short-versus-full length changed scores. This supports dispatch/shape sensitivity for its older math-SDPA path, without proving every mask or the current efficient path.
- **Q0PREFIXLAYER:** earliest saved divergence occurs at layer0 MLP on5090 and layer0 attention on4090, including position0. It demonstrates an upstream problem in an older prompt/path, without identifying the current projection or CUDA kernel.
- **BF16 reduction False:** rehashed42 historical receipts and recomputed18 phase arrays. False-A still has actor maxima **.179443717 / .132807851**. False-B and its repeat were never saved; NATURAL17BF16FALSEV1 has preparation only. Disabling the flag is not a demonstrated repair.
- **SAMEENG0/cache0:** four/two selected-token within-engine checks passed. They do not cover this varied183-action full teacher-forced suffix. The later cached service was cost-pruned after17 markers at about .049token/s; repeating it unchanged is not recommended.

The real global geometry is32Q/4KV/head512, groups8. The former4-KV chunk still repeated2GiB per K/V tensor. Sourcev4 selects1KV, bounding each repetition to.5GiB. This repairs the identified materialization mistake; it does not prove score parity. Dense BF16 dequantized learner linears and packed Marlin serving linears remain different operation paths. The configuration excludes the tied head from quantization. Missing paired resident hidden/weight/logit tensors prevent attributing all residuals to that engine difference.

## One smallest next discriminator

After current Capacity work, prepare a **matched-hidden-row crossover** using the unchanged NATURAL17 IDs: one1394-token midpoint forward and one1485-token full forward. Retain only final hidden rows1350/1389 (actions49/88) from each, plus native selected pre/post-softcap logits and logsumexp.

Score those four rows together in **one identical8-row head call**, padding with duplicated captured rows and excluding padding from comparisons. Keep the same tied BF16 head, BF16 softcap and FP32 normalization. Four retained BF16 rows need only43,008bytes/rank; no additional backbone forward or cached generation is needed.

This identifies whether the dominant shift survives a common head shape and comes with changed hidden rows, or how much arises in native head batching/normalization. It supplies evidence for a targeted repair; it does not itself open the optimizer gate. Any repair still must pass all183 actions and existing prefix/all-rank limits before genuineK6.

## Audit scope

Only read-only stdlib CPU analysis/source reads and these new immutable reports were performed. Capacity4 was left undisturbed. JSON includes exact evidence hashes, reproducible analysis, raw successful results and preserved lookup/fixture failures. The initial same-hardware dictionary assertion incorrectly included per-rank operator counts; the corrected score/input-only check passed. No launch, implementation, model, GPU, Docker, unit or lease changes.
