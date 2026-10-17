# CPU-only queued closed-audit adapter, v10

This adapter is prepared, not enqueued or started. The primary coordinator owns
CPU queue admission. It starts no GPU job, container, model or profiler and has
no GPU successor or availability notification path.

`queued_audit.py` polls ONLY the exact declared parent queue receipt, at1s
intervals by default, for at most720s. It never discovers or reads worker files
while waiting. Missing, partially written or nonterminal receipts remain pending.
A terminal finished_utc plus integer exit_code permits a single invocation of the
unchanged SHA-pinned V9 auditor. Failed/timed-out GPU parents are also forwarded,
so V9 retains available failures, numerical-only results or missing-trace partials.

The child audit has at most120s, uses the same queue-controlled CPU affinity,
clears CUDA_VISIBLE_DEVICES and sets common math-library threads to1. The adapter
captures stdout/stderr and return code, requires an audit result file, retains
timeout partial output and exits without any further workload or promotion.

Proposed queue budget: CPU-only,2threads/2GiB RAM/900s outer timeout. Maximum
receipt wait720s plus audit120s leaves60s outer overhead. The coordinator should
choose admission time appropriately; a missing receipt after720s is a retained
failure, never an implicit permission to launch or retry GPU work.

Exact proposed command/source pins and output path are in proposed_job_v1.json.
No queue command was run. Eight cheap tests cover receipt-only bounded polling,
failed-terminal forwarding, no child/worker access before closure, label mismatch,
exact source/argument forwarding, timeout retention and absent-result failure.
All synthetic fixtures are CPU control-flow tests, not GPU evidence.

At runtime the fresh output directory retains provenance.json,
parent_receipt_wait.json, audit.stdout.txt, audit.stderr.txt and closed_audit.json
when produced, plus completion.json/failure.json as applicable. Existing outputs
are never overwritten. The original parent receipt and worker files are read-only.
