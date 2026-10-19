# In-process mixed FULL witness: rejected joint gate

Actual native `InprocClient` objects are verified in both phases on both GPUs.
The offline engine mode is set before importing vLLM; no batch-invariance mode,
precision, attention kernel, sampler or nine-case output gate changes.
GPU0/SM120 exits1 after189.16s: cold128 first differs at index60, while its other
eight cases match. GPU2/SM89 exits0 after142.93s with all nine cases matching.
All32 source pins per architecture verify in the [closed audit](closed_audit.json).
Original uniform graphs,35 PW captures, query-length families and successful
native one-query/multi-query mixed FULL replay are verified.

The cold call again uses only original eager8192/4000 prefill and uniform FULL
decode paths. The cause of its output difference remains unresolved; default
native variation documented by V230 does not establish that this candidate
preserves every output. Joint admission fails and the V229 ADK preparer stays
unexecuted. The aligned V235 trace additionally finds only0–3 small-prefill
steps per GPU in5s, so further integration of this limited capture range is
held while pursuing changes with broader scope. This count is not a duration
or achievable-speedup estimate.

All failures, phase outputs, incremental dispatches and pinned sources are
retained. Task accuracy, sustained600s/all-ten-minute50% MFU and energy gains
remain unqualified.
