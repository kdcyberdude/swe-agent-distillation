# Prior quality evidence remains binding

The15October full31B comparison used vLLM0.30.0, Torch2.13.0 and
Transformers5.17.0. Native TP2/PP3 versus stock TP1/PP6 failed the paired
functional gate: GSM8K index831 and HumanEval index130 were stock-correct and
candidate-incorrect. These are zero-based public dataset indices, not SWE task
numbers. Matching aggregate math scores did not make the candidate acceptable.

The current ADK reference runner itself configures TP2/PP3. Its valid timing
windows establish a controlled performance baseline, not a new full-quality
approval or an erasure of the prior failure. The new image, serving GPU order,
prefix policy and compilation settings differ from that older quality run;
neither result may be silently substituted for the other.

The new weighted PP3 and two5090 TP2 layouts are short diagnostics only. Before
any layout promotion, reuse the old failure examples as early regression
screens, retain the stock PP6 quality reference, and satisfy the unchanged full
paired functional gate. Do not repeat an unchanged known-failing configuration
as though it were an untested candidate.

The older E2B fast-prefill candidate also remains rejected:15stock-correct
examples became incorrect in its full corpus. The current E2B native baseline
and new cache control keep fast prefill disabled. Selected Mirage E2B
projections have not established a model speed gain and remain disabled.

Sources: the retained15October [quality summary](../../mirage_20261015/gemma-qat-tp2-full-quality-grade-20261015-v1/worker/summary.json),
[native provenance](../../mirage_20261015/gemma-qat-tp2-full-quality-generation-20261015-v1/worker/stock-pp6/provenance.json)
and [historical report](../../mirage_20261015/README.md).
