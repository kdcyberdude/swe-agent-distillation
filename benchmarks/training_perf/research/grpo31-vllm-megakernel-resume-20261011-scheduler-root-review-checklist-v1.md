# Root review and proposal assembly

Use `scheduler-root-inputs-template-v1.json`. Root supplies a fresh
`RESUMHEADPP1...` ID, port, two child CPUs, one disjoint parent CPU and an absolute
fresh authority filename prefix. The prefix derives six authority/review paths;
the manifest path derives from the original LAB experiment namespace. The helper
reads those inputs only with explicit `--prepare`:

```text
/usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/grpo31-vllm-megakernel-resume-20261011-scheduler-root-proposals-v1.py --prepare --inputs /ABS/ROOT-INPUTS.json --output /ABS/FRESH-PROPOSAL-BUNDLE.json
```

It emits one reviewable JSON bundle. **Every proposed admission/review/lifecycle/
queue-permission flag stays false.** It never writes an authority file, invokes
the manifest builder, enqueues, launches or reads model/DSO/interpreter payloads.
Original startup/runtime/parent templates are cloned from exact closed controls;
the complete470-entry source union is assembled automatically with conflict checks.
There is no need to reconstruct the inherited461-entry private map manually.
Two historical control-source entries are marked `retained_review_only_sources`;
the separately emitted required manifest map does not demand that a new actor
carry those obsolete dispatch-control files.

The bundle contains exact proposed review, lifecycle, actor availability, startup,
runtime and parent schemas; final intended paths; unchanged retained authority
references; and the exact existing manifest-helper command. It deliberately does
not rename an old manifest to manufacture a new one. Actual manifest generation
must run the existing `scheduler-helper-v1.py --assemble` after root provides
genuine startup/runtime admissions, preserving model/header/full-source gates.

Review these concrete source differences:

1. `scheduler-runtime-v1.py`: private method comes from staged V2 SHA84d58...,
   preserving all actual native hooks and `torch.inference_mode`; the only model
   body change brackets native FULL/PIECEWISE/eager dispatch plus connector finish
   with events. AST inverse restores the entire original method. Registration and
   finish call their original functions first. Original q/render/seed/stop/shared-KV
   postcheck runs before the profiler owner/source/ID/finite-interval check.
2. `scheduler-assembly-v1.py`: attach only after original successful actual
   post-load witness and before requests; original BASE/no-adapter checks remain.
   Original preflight timeout changes180→140; no model, math or argv change.
3. `scheduler-profile-v1.py`: only original two real requests are registered in
   this worker;64 event pairs maximum and new observations stop after30s. An
   already-running native forward may finish after that collection deadline;
   it is never cut short by the observer. No timing synchronizations enter the
   model path. Event retirement checks readiness at successful native finish,
   and the exact original instance-bound method is restored before export.
4. `scheduler-parent-v1.py`: unchanged actual lease/owner/PIDFD cleanup bodies;
   source-proven namespace/lifetime edits only. Readiness105s, HTTP30s, runtime140s,
   original stop90s, parent230s, queue240s. A startup that misses105s is a failed
   diagnostic; do not extend its budget implicitly.
5. `scheduler-controller-v1.py`: all six inherited GPU EX descriptors are
   required before the original inherited lab descriptor upgrades to EX. This
   is **all6 isolated queue reservation, only GPU0 loading**. GPU6 remains out.
   GPUs1–5 cannot run concurrent GPU work while this legacy global EX is held.
6. Worker/site/helper/PREP rebinding is exact namespace/hash substitution over
   the original lifecycle. `scheduler-job-proof-v1.json` covers13 source/mock
   checks, including actual generated systemd argv49GiB/no-swap/control-group
   cleanup; the original14 event-bound tests remain separate. These are not
   runtime fit or quality evidence.

Root review must include the source union exported under
`proposals.review.reviewed_source_sha256`. It includes the controller entry that
the original wrapper explicitly checks. The bundle also exposes the eight changed
runtime/control source pins separately. Clearing blockers and issuing a successful
review remain root decisions; the helper cannot turn those flags on.

Required fresh root checks and issuance order:

1. Finish the active operation job, then inspect current all6 leases/owners,
   GPU0 added-memory headroom≤30000MiB, port, three CPUs, host50GiB and artifact
   envelope. Supply a retained current queue/owner snapshot reference if desired;
   the proposal never interprets it as permission. Issue fresh review, lifecycle
   and availability documents. Actor availability still lists GPU0; additionally
   retain `isolated_queue_GPU_indices:[0,1,2,3,4,5]` for the outer queue.
2. Issue startup with the new private PREP, the same original diagnostic packet,
   current native DSO root identity and140/230/240 envelope. Its exact schema is
   `grpo31_resident_decode_startup_admission_v1`; retain native_M2 seeds2026092900/1,
   maxseq2, KV4831838208, context32768, BASE and selected layer5.
3. Re-run this proposal helper with `existing_root_refs` mapping `review`,
   `lifecycle`, `availability`, `startup` to actual `{path,bytes,sha256}` references.
   It validates those supplied schema/resource/source bindings, then fills the
   runtime proposal's exact approved startup hash. Issue original runtime schema
   `grpo31_original_K6_native_M2_runtime_admission_v1`, retaining original26790-byte
   operands SHA8939e5..., original2048 cap, once-only POST and30s wall limit.
4. Invoke the exact `manifest_build.argv` from the bundle with those real startup
   and runtime files. This is the existing create-only helper; source/header/model
   validation remains mandatory. Then re-run proposals with actual `runtime` and
   `manifest` refs to bind the final parent proposal.
5. Issue `grpo31_private_startup_parent_root_admission_v1` with actual source
   review, sealed manifest, startup, availability and queue composition refs;
   exact new parent PREP and resource envelope; all6 isolation; and true original
   authority/queue-handoff fields only after root's own review. Enqueue the exact
   controller command with the final parent SHA. No helper-generated proposal is
   dispatchable.

Retained references are automatic, not renewed:

- Original current diagnostic packet SHAfd30e9... and current-boot preparation
  SHA9c7314...; native library authority SHA4c3dcd... and original authority review
  SHAc60ade... remain exact.
- Current model identity bridge SHA2795fb... links the retained full payload hash;
  current interpreter identity SHAacecd1... links the retained executable hash.
  The helper verifies current boot and unchanged model/native/interpreter stats
  without reading payloads. The runtime still verifies actual loaded-library,
  PID/start-tick/invocation/cgroup and GPU UUID joins.
- Original diagnostic preflight continues its7,103,356-byte source-text map pass
  and266,888-byte header witness reads where called. The proposal helper adds no
  full-framework/DSO/model hash or repeated global reference gate. Do not silently
  remove the inherited gates to save time.

Separate acceptance: both original HTTP requests finish once; existing native
token/q/seed/current-policy/shared-KV closure passes; profiler records finite
native stream intervals with actual graph modes; method restoration is witnessed;
exact owned cleanup and lease reconciliation finish. No per-kernel fusion,
simultaneous full32K M2 fit, gain, training quality or whole K6-cycle claim follows
from this diagnostic alone.
