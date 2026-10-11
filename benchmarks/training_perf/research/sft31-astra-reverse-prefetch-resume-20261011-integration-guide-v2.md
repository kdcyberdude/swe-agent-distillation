# V2 manifest correction; V1 retained

V1 is rejected before launch: its manifest omits the inherited controller's
required `diagnostic_timing=true`, and its NUMEXPR environment keys violate the
real queue validator. V2 retains the frozen scheduling implementation, scalar
observer, N1 readers and budgets. New worker/controller/PREP/AP/job identities
prevent confusing the correction with V1 evidence.

The V2 manifest sets `diagnostic_timing=true`. Its environment contains only
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. The frozen controller sets both NUMEXPR variables
to4 before importing providers; they are deliberately absent from queue metadata.
No queue policy or validator is modified.

`prepare-v2.py` composes the actual inherited controller, inventories all job
fields used by its two queue predicates, serializes the complete manifest, calls
the real `gpu_queue.validate(..., verify_sources=False)`, and executes the original
complete resource predicate against that serialized manifest. The first attempt
at full source hashing hit the64MiB cumulative read guard after composition;
that failure is retained. The742-file registry was49,857,528 B by stat at that
attempt. Root performs full source verification once during admission; no extra
CPU jobs repeat that registry scan merely to obtain a PASS. Preparation also
records the actual V1 environment and missing-field rejections. No queue API,
lease operation, GPU telemetry or model access runs during these checks.

Root must still create the new AP using the established capture-envelope source,
cost and fresh-authority schemas. Use V2 worker APS/PREP and job label from PREP.
Build the final manifest source map exactly as `{**AP['source_sha256'],
str(AP_path):sha256(AP_bytes)}`; do not merely append authority pins to a broader
registry. The inherited controller requires exact equality, not containment.

The thin `assemble-v2.py --run --arm candidate --inputs ROOT_INPUTS` adapter uses
the established capture assembler and root-input schema. It changes only V2
identities, candidate-only scope, exact tightened budget and the decision text.
It creates the AP, runs the inherited real worker admission, constructs the
diagnostic manifest with the exact AP/source union, and invokes the real queue
validator with full source checking. Root retains this admission receipt. The
read-only `manifest-check-v2.py` can additionally evaluate the complete inherited
resource predicate and source-union/argv equality; do not run another full source
scan if the same final bytes already passed root's admission scan. All are preflight only:
actual PID, expanded launch argv, actual job/launch JSON SHA equality, live GPU
owners and inherited leases are checked only by the real controller at launch.
The PREP preflight explicitly leaves final AP/source-union verification pending;
it cannot prove metadata that root has not created yet.

Original screen cost remains one warm/reset/genuine Adam1, exclusive GPUs0-5,
GPU6 excluded,180s queue cap,170s controller,150s child/rank/worker,24 CPU threads,
4 worker threads,180GiB host RAM and unchanged per-GPU caps. No new tensor/trace
exports. No numerical, quality or performance qualification is inherited.
