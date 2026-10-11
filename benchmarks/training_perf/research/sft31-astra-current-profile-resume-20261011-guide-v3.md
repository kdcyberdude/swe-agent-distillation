# Ready V3 manifest repair

V2 failure is preserved. Its inherited controller required diagnostic_timing=True,
which the complete V2 manifest omitted. V3 adds that field and changes only owned
worker/controller/PREP/AP/label/manifest/assembler identities. Math, observer,
source-route transformation and100/105/115/120s budgets are unchanged.

Use preparation-v3.json and assemble-v3.py. Root supplies the same exact three
pinned root_source_review/root_cost/current_authority refs as documented in
V2, but reviews the new V3 PREP source map and issues fresh authority. Run:

    assemble-v3.py --run --inputs /absolute/root-issued-inputs.json

This creates admitted-candidate-v3.json and queue-manifest-admitted-v3.json,
performs admission and issues no authority, queue call or lease. Root dispatches.

The CPU check deserializes the COMPLETE proposed manifest from disk, extracts the
actual composed controller resource require() predicate via AST, and evaluates it
against that manifest and proposed plan. It reproduces V2's missing-field
KeyError, verifies V3 passes, then invokes actual gpu_queue.validate with
verify_sources=True on the complete serialized V3 manifest. No GPU sampling,
controller invocation, queue operation, Torch import or trace read is performed.
Actual PID/argv/launch/source-map binding remains the unchanged inherited runtime
guard, earned only after root issues AP and the queue creates its real launch.
