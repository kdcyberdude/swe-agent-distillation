# Full functional quality of the current MTP4/M32/q5 serving policy

GPU412 completes all1,501original frozen functional examples and exits0 after
222.26seconds. [Independent CPU413](closed_audit_v413.json) exits0 after2.66seconds,
validates all740source pins, request/usage/context/rank/cap/completeness and
grade accounting, and verifies six actual M32 and six guardedq5 startup headers.
These headers establish installation, not final q5 selection counts.

The original zero-margin paired quality verdict is **inconclusive**. GSM8K is
1,081/1,319versus1,088reference correct; HumanEval117/164versus115; retrieval
18/18versus18. There are26gained and31lost cases: aggregate1,216/1,501versus
1,221, delta−0.333pp with95%paired interval[−1.341,+0.671]pp. Simultaneous
per-benchmark intervals cross zero. No quality promotion or proof of degradation
follows. All original outputs and failures remain retained; no regrading or
repeat-until-pass run is performed.

The target is the exact V402 model-serving configuration: original W4/group32
checkpoint, BF16 state, native MTP4/standard verifier, M32/local2D/guardedq5,
TP1/PP1/DP6, API6/B128/P8192/.95KV and32K ceiling. Only the localhost port and
state/output namespaces change. Original prompt IDs, physical GPU routing,
greedy seed42, natural stopping and512/1024/128 output caps remain. The same
dataset hashes, CPU grader and grading-image digest are bound. Answers and
HumanEval tests remain in the host grader and never enter inference payloads.

The full corpus is1,319GSM8K,164HumanEval and18retrieval examples. The
[original context coverage](context_coverage_v414.json) records six31,485-token
retrieval inputs; most math/code inputs are shorter than512tokens. This is
full original functional coverage, with explicit long-context examples. It
does not establish a uniformly full32K workload or ADK task accuracy.

The source uses the existing functional campaign directly, so it starts no
ADK workspace/setup forks. Its separate24GiB scratch admission and estimated
8GiB output/cache budget fit current free space. This leaves the ADK64GiB
startup and16GiB runtime safeguards unchanged. Resources are exclusiveGPUs0–5,
26CPUs,200GiB Docker/208GiB queue RAM and1800s whole-job limit. No deletion or
GPU6use is authorized by this functional campaign. The original prepared
host-setup screen still awaits scratch headroom after the separately approved
35.95GiB cache cleanup.

Nine CPU regressions pass: original full-corpus uniqueness, payload/grader
isolation, caps, routing, paired uncertainty and new MTP-before-inference
ordering. Initial bare-interpreter dependency failures are retained; cached
pytest on the existing benchmark environment passes without changing that
environment's installed dependencies. Preparation validates every original
input/reference request and native MTP4 witness before queue admission.

The completed independent CPU413 audit preserves all original source,
request/usage/routing/context/cap/completeness checks. Its exact inverse
derivation updates only the stale legacy answer-loss verdict to the existing
`paired_accuracy_v1` summary/statistics contract. Individual answer swaps remain
diagnostics. The zero loss margin and original simultaneous intervals remain;
nonsignificance or finite identical scores cannot establish population
non-inferiority. No repeat-until-pass, regrading or automatic successor follows.

This campaign supplies missing full-corpus accuracy evidence while performance
admission is unavailable. It measures neither ADK accuracy nor continuous600s
MFU, prefill/generation rates, board energy or bandwidth. The >50% goal remains
unachieved and the original complete performance/quality requirements remain.
