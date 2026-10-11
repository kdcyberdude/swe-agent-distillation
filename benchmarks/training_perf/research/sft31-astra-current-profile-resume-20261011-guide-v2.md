# Ready bounded V2 root packet

Use V2 worker/controller/PREP/manifest and the unchanged reviewed V1 observer.
V1 source and its packet are retained. Native model, corpus, objective, warm/reset,
Adam1, placement/cache, GPU UUIDs, GPU/RAM caps and native N1 accounting are unchanged.

Exact time limits are now explicit in the admitted AP: rank100s, worker100s,
child105s, controller115s, queue120s. Matching resource_proposal fields change only
rank_alarm_seconds, whole_child_seconds, controller_seconds, queue_hard_seconds.
Admission compares both maps to exact reductions of the original earned maps.
The original source factory still validates the earned route, then the final
rank source changes exactly signal.alarm(240) to signal.alarm(100). The runtime
plan is the new admitted plan. The composed native controller uses new AP budget
for child/total guards and controller alarm; its queue lease guard requires120s,
matching manifest120s. No previous300s queue envelope is accepted as current.

Root creates its existing three pinned metadata refs, then writes an input JSON:

    {"root_source_review": {"path": "...", "bytes": 0, "sha256": "..."},
     "root_cost": {"path": "...", "bytes": 0, "sha256": "..."},
     "current_authority": {"path": "...", "bytes": 0, "sha256": "..."}}

Use actual absolute paths, sizes and hashes. The source review must bind exactly
preparation-v2.json/source_sha256, source_review_passed=true, blockers=[],
all_qualification_held=true. Cost schema remains
sft31_root_numerical_capture_cost_v1, approved=true, limits exactly PREP.cost.
Authority schema remains sft31_root_numerical_capture_current_authority_v1, with
current boot/checkpoint/UUIDs and exclusive six-card lease evidence, age<=60s.

Run the pure create-only assembler with the benchmark interpreter:

    assemble-v2.py --run --inputs /absolute/root-issued-inputs.json

It issues no authority, acquires no leases and never queues. It writes exactly
admitted-candidate-v2.json, calls inherited fresh admission immediately, then
writes queue-manifest-admitted-v2.json. Any failed AP is retained. The admitted
manifest must be dispatched by root within fresh authority validity.

Exact AP construction starts with candidate earned AP from PREP.arms.candidate.AP;
changes schema to sft31_root_admitted_numerical_capture_v1, job_label to PREP's
candidate label, budget/resource_proposal to the reductions above, and adds
numerical_capture={contract:PREP.capture_contract, plus three root refs}.
source_sha256 is exactly earned.source_sha256 union PREP.owned_source_sha256 union
PREP path/hash and the three root metadata path/hashes. No arbitrary source
superset. The manifest source map is that AP map plus the new AP path/hash.

Keep V1 trace interpretation/observer-overhead limitations. CPU verification
composes the actual current controller, N1 verifier, exact queue/child/controller
guards and rank rewrite. GPU execution and actual trace fit remain untested.
