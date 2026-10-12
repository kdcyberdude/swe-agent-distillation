# V2: missing queue output parent fixed

Use `controller-v2.py` and `preparation-v2.json` under this prefix. V1 remains frozen. The queue's `{output}` is `jobdir/worker`, which can be absent when the controller starts; V1 attempted to create its child directory and failed before launching the worker.

The V2 root AP schema is `grpo31_resident_vjp_controller_root_delegation_v2`. It adds `queue_job_directory`, an exact canonical **existing** queue job directory. Its `output_directory` must equal `<queue_job_directory>/worker/resident-vjp`. After the existing admission/source/library/lease checks, V2 rechecks this ancestry, creates only the immediate `worker` parent if absent, then creates `resident-vjp` with create-only semantics and mode0700. It rejects an existing result directory, symlinked parent, alternate ancestor or missing job directory. It does not recursively create arbitrary ancestry.

Queue command in the new held preparation uses the V2 controller and retains `--output {output}/resident-vjp`. Worker source, numerical scope, resources, parent/child identity, permit expiration, owned-group cleanup and terminal receipts are unchanged. The CPU proof compared unchanged function ASTs and exercised real temporary directories for absent and existing worker parents plus four invalid cases. Physical default-off passed. No framework/GPU/AP/queue/lease action occurred.

Static preparation read237,612B of named source/metadata, under the16MiB assignment, on CPU45/math1 with512MiB process limit and120s timeout. Root may retain this static preparation during the controlled SFT run. Issue the **actual** fresh AP/lease/library delegation immediately before later dispatch; the runtime<=600s AP freshness requirement is unchanged and is not applied during preparation. No actual AP or permit was issued here.

Root must update its independent controller review and sealed source map to V2 before admitting the existing synthetic Marlin/resident-VJP screen. Actual GPU numerical semantics and full-cycle quality remain unqualified.
