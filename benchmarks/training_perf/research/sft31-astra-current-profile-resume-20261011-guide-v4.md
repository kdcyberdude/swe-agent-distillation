# V4 bounded export-cap successor

V3's failed partial trace and deadline failure remain untouched; no complete trace
is claimed. CPU44's exactly2MiB prefix diagnosis found6509 complete events,
including5153 user annotations,120 attention forwards,60 VJPs and zero cpu_op
records. The prefix then enters kernel/runtime groups, with long demangled kernel
names. This supports the intended filter working but cannot estimate total size
or prove global absence. Installed Python source forwards the mixed activity
filters unchanged into native preparation; no filter correction was identified.

V4 changes trace file cap256→1536MiB and total artifact cap320→1600MiB, plus owned
worker/controller/PREP/AP/label/assembler identities. V2 observer is exactly V1
with that one constant changed. Native current arithmetic, scopes, original
warm/reset/one Adam update, source route, buffers and memory caps are unchanged.
No extra training, operand export or unbounded trace is authorized.

Existing rank/worker100s, child105s, controller115s, queue120s limits are retained.
RLIMIT_FSIZE is only a file bound: C++ export continued after failed writes in V3.
The parent's child/whole-job deadlines remain the required termination mechanism.
If the larger trace still fails or export cannot finish within those deadlines,
retain failure and do not silently extend the job or claim complete coverage.

Root reviews preparation-v4.json's changed source union and issues new source
review, cost (limits exactly new PREP.cost) and fresh authority. Use:

    assemble-v4.py --run --inputs /absolute/root-issued-inputs.json

Input format and root schemas match V3. This creates admitted-candidate-v4.json
and queue-manifest-admitted-v4.json with diagnostic_timing=True; it issues no
lease, authority or queue operation. Root alone dispatches.

CPU verification retains the actual serialized-manifest resource predicate and
queue schema check but does NOT rehash the full source ancestry. It reuses V3's
full-source invariant, checks only changed seams/pins, and leaves complete source
validation to root's fresh admission. No Torch import or trace read is performed.
