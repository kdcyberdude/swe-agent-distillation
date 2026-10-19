# Small-batch near32K global q5 attention

V449's full model fits24 physically separate near32K contexts and spends73.77%
of its measured full-batch decode phase in the target. The existing guarded M32
q5 path was screened at64–128contexts. This investigation tests the previously
unmeasured8/16/24/32context range using the original31485-token BF16 capture,
eight query heads, one KV head, width512, full valid prefixes and the last five
original causal query positions. Each context owns separate pages; invalid
final-page slots contain NaNs. No model, precision or serving setting changes
in the operation screen.

The new geometry plus retained tile/source/fallback/buffer controls pass21CPU
tests before GPU admission. GPU452 exits0 after16.24seconds. All three paths
(native, retained M32 and retained native split2) pass the original FP64/BF16
RMS/excess/native-difference and finite-output gates before timing. Ten
alternating warm/256MiB-evicted eager and graph calls include segment reduction.

| Contexts | Native/M32 graph ratio, warm / evicted | Native/split2 graph ratio, warm / evicted |
| --- | ---: | ---: |
| 8 | 0.741 / 0.742 | 1.400 / 1.404 |
| 16 | 0.756 / 0.756 | 1.420 / 1.414 |
| 24 | 0.764 / 0.765 | 1.416 / 1.412 |
| 32 | 0.799 / 0.802 | 1.448 / 1.432 |

Ratios above one favor the candidate. M32 regresses in this range. Only split2
passes the predeclared1.10x24-context graph threshold in both cache states.
CPU453's container path-resolution failure is retained; it happens before
numerical work. CPU454 fixes the controller-only repository lookup and exits0
after7.77seconds. It checks all22GPU pins/snapshots, freshly recomputes the
original last-five FP64 rows, verifies9,830,400saved output values and rederives
all raw timing medians. This shortlists a model witness, without admitting a
serving policy or useful-MFU claim.

The [model contract](model_prospective_contract_v455.json) keeps the original
QAT/BF16 target, BF16 assistant, MTP4 standard verifier, V2/uni/async, P8192,
32768-token cap,24private31485-token inputs and the primed128-token sampling
protocol. A diagnostic branch selects split2 only on5090 at24contexts with
exact120x8x512 BF16 queries and NHD/block16 KV. Nine additional CPU dispatch
regressions pass; all other architectures, batches, query lengths, windows,
head sizes, dtypes, padding and KV shapes retain the complete prior fallback.
The actual pinned-image installer/RPC preflight passes without CUDA. Its
missing-config and cap-dropped-root permission failures remain retained; the
passing preflight uses the prior byte-identical readable config fixture.
Original model bytes and permissions remain untouched.

Native456 and split2457 are serial fresh engines. The candidate is installed
before graph capture and remains static throughout its engine. The inherited
phase labels native_before/native_after mean absence of phase timing hooks;
they do not switch that engine back to native attention. The three post-primer
passes must match within each engine. Cross-engine output/cache/stop/input,
physical-page and committed-position checks remain a separate required gate.
Costs are4CPUs/24GiB host/30GiB GPU/420seconds per engine, with the unchanged
20GiB Alex startup check. No ADK workspace, disk exception or guard reduction
is involved. The existing full-ADK scratch placement approval remains pending.

Native456 exits0 after220.70seconds and split2457 exits0 after224.08seconds.
Both pass their internal24-request repeat gates. Their three post-primer wall
times are1.7218/1.7156/1.7189seconds and1.5662/1.5666/1.5669seconds. The candidate
records63Python split2 selections including capture. These are raw diagnostic
observations; they establish no qualified whole-model or causal speedup.

A preliminary JSON inspection finds only3/72exact native/candidate post-primer
request matches. A separate comparison of retained native449 and freshnative456
also differs on21/24requests. Thus the candidate remains **unqualified** and the
native-run variation prevents attributing the mismatch solely to split2.
The predeclared gate is not relaxed and no serving policy is promoted.
The independent240-reply CPU458 audit waits behind the live controlled comparison
and then exits1 after4.92seconds at the declared cross-engine parity gate.
Both within-engine audits pass:85source pins/snapshots perengine,120replies and
canonical ledger counts/FLOPs each, physical disjointness, nearfull cache hits,
full target graphs and fused full draft graphs all verify. The complete72case
comparison is saved before the final rejection. Exactly3/72cases match; no
failure is relabeled as a successful model witness.

The exact installed sampler/drafter source captures and
[CPU seed setter proof](CPU_native_seed_review_v459.json) retain the next
question. The native setter preserves explicit seed42 in all24fixture slots;
the drafter copies seeds without an offset. The standard verification/Gumbel
source consumes per-request seeds and positions, with a fixed draft noise salt.
This proves source behavior only. Actual GPU seeds, positions, draft/target
logits and the cause of cross-engine native variation remain unmeasured.
A runtime-state capture is needed before claiming that native sampling ignores
the seed or that the candidate caused quality loss.

Operation452/CPU453/CPU454 sources, raw outputs, failures and receipts are
retained in sibling run directories. Per-run compiler caches and originals
remain on Alex. No ADK prefill/generation/power/bandwidth, zero-loss task quality
or sustained>50%MFU result follows. The best retained short ADK MFU remains
36.45–36.51%.

The [compact model closure](model_closure_v458.json) and
[full failed-gate report](../../runs_query5_small_model_failed_CPU_v458/worker/results/comparison.json)
retain the authoritative outcome. Native/candidate uniform-q5 frame counts are
38/37. Raw median generation and mean target phase ratios are1.0973/1.1910;
these remain unqualified because generated content differs. They establish
neither causal speedup nor equivalent-quality throughput. No new precision,
sampling, verifier, compaction, concurrency or production attention policy is
promoted. Both GPU model leases are terminal and their exact containers are
absent. Queue/completion snapshots and all successful/failed CPU outputs remain.
The generated runtime caches and128MiB raw ledgers are preserved on Alex.

The installed default-graph source also includes120tokens among its ordinary
small-batch buckets. This is source evidence only; actual production padded
shapes, selection frequency and end-to-end benefit remain unmeasured. The
experimental24context policy must not be broadened from these results.

The next action is runtime diagnosis of the native-control variation, preserving
the actual temperature0.2/top-p0.95/seed42 protocol. Capture request GPU seeds,
temperatures, positions and target/draft logits before the earliest token
mismatch, in fresh native controls. Do not substitute an easier sampling policy
or relax the gate to turn the failed model trial into a pass. The best short
ADK useful MFU and all goal qualification gaps remain unchanged.
