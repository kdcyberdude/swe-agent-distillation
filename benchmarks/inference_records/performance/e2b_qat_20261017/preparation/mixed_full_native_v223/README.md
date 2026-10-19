# Native query-path-preserving mixed FULL witness: V223

Both bounded jobs are closed. GPU0/SM120 exits1 after183.38s; GPU2/SM89 exits0
after136.96s. All28 source pins per architecture verify against the retained
queue sources. Both phases exercise native V2 dispatch and successful FULL
replays, including original uniform decode and explicit one-query/multi-query
mixed graphs. Every19 original uniform descriptor remains in priority order.

All nine4090 emitted-ID/stop cases match. On5090, the cold128 greedy response
first differs at zero-based token58; its other eight cases match, including the
exactly-one-uncached-query case. The native control matches all eight common
cases from V211 and V217 exactly. This is a rejected candidate, not evidence of
native variability or an allowed accuracy loss.

The [closed audit](closed_audit.json) and the two retained run directories keep
both phases, partial/failure records, source snapshots and queue receipts.
The original input is canonical task#21 `fastapi_5077`,12,120 prompt tokens;
suffixes copy original prompt tokens only. No reference fix or verifier data
is supplied to the model. This witness establishes neither task quality nor
whole ADK throughput/MFU. The prior metadata mismatch is fixed structurally;
it did not fix the observed5090 cold output difference.

V226 tests one further capture-plan difference: retaining all35 native
piecewise capture objects before the extra FULL captures. V223 removed those
captures. Their effect on cold compilation/replay remains a hypothesis until
the new matched GPU witness closes. The output gate remains unchanged.
