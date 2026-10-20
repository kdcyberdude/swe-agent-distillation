# Native MTP2/q3 model witness: token gate failed

Both original GPU attempts finish without timeout or resource violation and
exit1 at the predeclared model-output gate. The independent CPU closure exits0
in2.0930seconds and reproduces both failed verdicts. CPU success means the
analysis completed; it does not mean the candidate passed.

| Check | GPU0/5090 | GPU2/4090 |
| --- | ---: | ---: |
| Whole diagnostic seconds | 138.8668 | 126.9055 |
| Native-before/after equal cases | 125/125 | 125/125 |
| Candidate equal cases | 45/125 | 45/125 |
| Original five controls equal | 5/5 | 5/5 |
| Independently reconciled responses | 375 | 375 |
| Actual candidate q3 calls | 1365 | 1309 |
| Count120candidate calls | 1309 | 1309 |
| Model witness passed | false | false |

All finish reasons and generated-token counts match. Eighty diagnostic
batch-holding requests per card differ in emitted IDs. Native repetitions match
every gated emitted-ID/stop/control field; this failure cannot be assigned to
native repetition.
The [first-divergence diagnostic](first_token_divergence.json) finds the earliest
zero-based output index5on5090 and28on4090. The native identical-prompt batch
itself contains13distinct token streams on each architecture, repeated exactly
before/after. These are descriptive observations, not a demonstrated numerical
cause, benchmark score loss, or semantic equivalence.

[Independent closure](closed_audit_v502_cache.json) retains the original
token-equality failure and all750responses. Its original source, native runtime,
standard verification, q3 count/architecture dispatch, stop/control, prefix-cache
and committed-position/useful-work checks remain unchanged. No case is removed
and no retry, threshold change, or serving admission follows.

[Complete retention](complete_model_retention.json) passes60/63GPU source pins,
64CPU pins, both original raw-ledger hashes, and every original comparison and
375-response reconciliation. GPU archives contain75/78files; the CPU archive
contains69files/2,997,669bytes. All failed results, raw model-call IDs/stops,
source snapshots and partial/failure metadata are retained. Original raw
ledgers and caches remain onAlex. No model precision or baseline is changed.

All six CPU control/rejection regressions passed before launch. The initial
preparer failed its conservative textual-inverse guard because the proposed
replacement was a substring of the old expression. Its source and failure are
preserved. The corrected explicit Boolean expression passes the exact source
inverse and actual constructor binding; no GPU test was run under the initial
preparation.

The operation FP64 gates and isolated speed ratios remain valid for their own
represented inputs. They did not establish full-model token invariance. The
next bounded diagnostic is specified in
[ACTUAL_INPUT_DIAGNOSTIC.md](ACTUAL_INPUT_DIAGNOSTIC.md): compare both kernels
against FP64 on the same actual decode Q and paged KV before attributing the
token differences or making a new model/performance proposal. The failed
token witness remains failed regardless of that later diagnostic.

The current prospective quality contract remains the user-selected
[`frozen_benchmark_nonregression_v2`](../quality_benchmark_nonregression_v631/user_decision.json):
no lower score on any original frozen benchmark, complete unique paired items,
original numerical checks, and separately reported uncertainty. It has not
been evaluated for q3. Token changes alone establish neither quality loss nor
quality preservation, and do not qualify that benchmark gate.

The clean120second serving best remains48.659334–48.947909%MFU. Sustained600seconds
with all ten minute lower bounds above50%, useful full32K occupancy, benchmark
quality, ADK task quality and equivalent-quality whole-job time/energy remain
unverified. No six-GPU q3 serving run is admitted by these results.
