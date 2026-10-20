# MTP2 fails the original frozen-benchmark score floor

Independent CPU705and710audits pass source, request/token/rank, usage/cap, completeness and grade-accounting checks for both1501-case runs. APC is enabled on all six actual engines. The candidate additionally passes its matching numerical/native-MTP2/M32 composition and startup-source checks. Those numerical checks do not qualify its benchmark scores.

|Benchmark|Original reference|Current MTP2|Fresh native diagnostic|
|---|---:|---:|---:|
|GSM8K|1088/1319|1077/1319|1087/1319|
|HumanEval|115/164|119/164|114/164|
|Retrieval|18/18|18/18|18/18|

The user-selected rule requires no lower score on **each** frozen benchmark. MTP2fails GSM8K; improvements elsewhere cannot offset that failure. Its GSM8Kpaired95%delta interval is[-1.862239,+0.182635]percentage points, with simultaneous interval[-2.100616,+0.415472]. Population non-inferiority remains inconclusive. The fresh native run is one observed repeat and never replaces the original higher reference or estimates population serving variance. Actual generation order was MTP2then fresh native, after the first native setup attempt stopped before any model request.

Against the original, MTP2has857/1501token-identical outputs,24score gains and31losses. Fresh native has1166/1501token-identical outputs,10gains and12losses. MTP2has17GSM8Kgains and28losses;17of those28losses change natural stopping to length termination. These descriptive strata identify neither a causal kernel effect nor a justified cap change. Full details, paired uncertainty and per-replica conservation are retained in[observed variation](observed_variation_v716.json).

Corrected CPU726retains and verifies3351files totaling1,480,721,085bytes, including the original failed CPU721bookkeeping attempt. All raw APC and step ledgers are copied and hashed; large files are split into at most64MiBbyte-reconstructable parts. Every response, source snapshot, request and grading outcome remains intact. The earlier zero-model native setup failure is already retained separately.

The native RPC wrapper passes all five CPU integration checks in724, including actual fresh runpy dispatch, unchanged command tail/deadline, whole-module AST inversion, delegation/restoration and stale executable/evidence/helper rejection. The original719test-fixture failure is retained; production guards were unchanged. This is separate from the prior22transport cases and actual768-waiter0.070171GiBPSSsnapshot. No loaded host-memory, inference speed, quality-repair or MFU improvement is claimed.

The previous48.6593–48.9479%120-second MFU frontier remains performance-only and fails this quality rule. No continuous600-second/all-ten-minute>50%, ADK task-accuracy or equivalent-quality whole-job time/energy qualification has been achieved.
