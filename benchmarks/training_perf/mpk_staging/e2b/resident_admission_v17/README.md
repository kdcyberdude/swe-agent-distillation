Resident admission V17 — CPU-prepared gate correction, no candidate admitted

admission.require_parent replaces the rejected V14 predecessor logic. Before audit or candidate/source reads, it requires terminal finished_utc, exact Python integer exit_code0 (bool rejected), explicit timed_out=false and intended parent label/command. The exact pinned --spec/--spec-sha256 command arguments must match the actual candidate spec bytes. Candidate directory, GPU identity, factory32K/24K policy and complete source manifests/bytes are checked. The closed audit must embed that same receipt and bind its RAW receipt bytes and candidate/factory specs via evidence_sha256. All original prerequisite checks remain, plus terminal_success. Existing resident resource/Nsight checks are copied unchanged after the new gate.

resident_factory.py is the actual V14 constructor with only new gate integration and a pinned exact V15 lifetime auditor requirement. runner.py/commands.py are byte-identical V14 copies. trace_audit.py is byte-identical primary coordinator_runtime_v1/resident_lifetime_v15: actual global worker_kernel/scheduler_kernel, failed parent rejection, lifetime OVERLAP >= full device END span. No mode/geometry/arithmetic/stopping changes.

Future parent binding fields required in the immutable resident spec:
- onepass_queue_receipt: exact terminal receipt file; onepass_queue_label: intended parent label.
- onepass_command: exact admitted queue command argv, including its unique --spec and --spec-sha256 options.
- onepass_spec_path, onepass_spec_sha256, onepass_candidate_dir and onepass_source_sha256: exact sealed parent candidate identity/complete source map.
- onepass_closed_audit and onepass_closed_audit_sha256: actual successful closed audit referring to that receipt and candidate.
- resident_trace_auditor_sha256: exact supplied V15 auditor hash; new private resident factory/admission/runner/auditor sources must all be in the resident source manifest.

No successor spec or synthetic success was generated. Actual original V4 receipt exit1 is rejected before audit reads. Observer V16 remains unadmitted/unqualified and is not accepted as a successor. A future successful ONEPASS parent needs a real closed audit before these fields can produce an admissible resident candidate. Current strict gates cannot be replaced by fixture evidence.

Eleven stdlib tests passed (seven admission negatives/closure fixtures and four copied V15 trace parser fixtures) on core30, one process, virtual-memory limit512MiB, timeout60s. Fixtures are explicitly SYNTHETIC-CPU-PARENT and create temporary files on /alex. Negative cases: live/failed/timed-out/bool exit, wrong parent/command/audit, raw receipt whitespace edit, edited spec/source/factory/audit and evidence mismatch. Actual V4 failure is independently exercised. No Torch/Mirage import, CUDA/API query, container, compiler, model or GPU job.
