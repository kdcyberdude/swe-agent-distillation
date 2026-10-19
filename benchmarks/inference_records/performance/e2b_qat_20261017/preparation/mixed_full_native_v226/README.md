# Retained native PW captures plus mixed FULL: V226

Both jobs are closed and retained with28 verified source pins per architecture.
GPU0/SM120 exits0 after188.83s and all nine output/stop cases match.
GPU2/SM89 exits1 after145.26s: cold128 first differs at index84; its other eight
cases match. Both architectures exercise one-query/multi-query general FULL
replay and original uniform decode. All35 original piecewise capture objects
are retained, preceding the72 FULL captures through the native capture loop.
This still fails the joint exact-output gate; no ADK performance run is admitted.

The new cold-call dispatch receipts locate a useful distinction. On each
architecture, both phases record129 dispatches:8192-token/one-request eager
prefill,4000-token/four-request eager prefill, then the same original uniform
FULL decode shape counts. The cold call never dispatches a newly added mixed
FULL graph. This is aggregate shape coverage, not a proof that every tensor,
request ordering or asynchronous step is identical.

Relative to V223, the5090 native control changes its cold128 answer and now
matches the earlier candidate answer; the candidate cold output is unchanged.
The4090 native control also changes its cold128 answer while the candidate's
cold answer stays equal to V223. These observations invalidate attributing the
5090 equality to the restored PW captures alone. V230 performs one predeclared
independent native repeat per architecture using the identical current phase
function. No retry-until-match policy or task-quality loss allowance is added.

The [joint audit](closed_audit.json) preserves both passes and failures.
Full phase JSON, incremental responses/dispatches, operation logs and queue
source snapshots remain in the V226 retained run directories. Existing QAT,
BF16, original masks/kernel source,32K, sampling and nine-case contracts remain
unchanged. Actual task accuracy and sustained600s/all-ten-minute50% MFU are
unqualified. The V229 performance preparer is source only and refuses admission
while the joint V226 witness fails.
