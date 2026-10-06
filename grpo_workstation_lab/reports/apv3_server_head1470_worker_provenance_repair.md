# APV3SERVERHEAD1470 worker provenance repair (CPU only)

The independent CPU review rejected the first package because the monitor could see `result.json` before its 5-second poll reached the short request phase and exit without a worker receipt. This package was never GPU launched. The existing experiment ID and files were revised in place before launch; the earlier hashes and rejection remain in `apv3_server_head1470_prelaunch_review.md`.

The revised monitor scans selected-GPU compute processes on every active tick, including `load_vllm`. It checks every process on the three pinned UUIDs against the exact owned unit cgroup and records PID plus `/proc` start ticks. Once all three UUIDs have workers, it writes a fsynced `monitor_receipts/workers.json` with the unit invocation, cgroup, main PID/start ticks and command digest. A result requires this durable binding even if the entire request falls between polls. A result that arrives before the first binding can still be accepted only if the current active workers are complete and bindable on that tick. An inactive unit with a result but no matching binding fails closed. A foreign selected-GPU process, changed complete worker set, or result without binding stops the exact owned unit; stale invocation cannot be stopped. The receipt proves observed worker provenance, not the head-stage measurement itself.

## Revised frozen bytes

| File | SHA256 |
| --- | --- |
| `orchestration/apv3_server_head1470_monitor.py` | `eb1514aef4ad66745779a96af9d80ab12c051994efa89d57a740174f0395e322` |
| `tests/test_apv3_server_head1470.py` | `8c9512a3b4cbd2e589248648586970138b06fa693b89ba740e064d4aa158ed3f` |
| `experiments/APV3SERVERHEAD1470/manifest.json` | `6dd973183b97722a9f6eb90ad33a49ea71922807b81cdcb4ed785b938772d363` |
| `experiments/APV3SERVERHEAD1470/external_controls_plan.json` | `72e476d3cb804ac69a1378fd8650b93daecbb92aa1b41db20cde41169c622c1e` |

The manifest pins the revised monitor SHA; the control plan pins both revised monitor and manifest SHAs. The actor, instrumentation, sitecustomize, installed vLLM, model and input source pins remain as in the first independent review. The exact lease, GPU unit, telemetry and monitor commands are unchanged. Revision fields document the in-place repair.

## CPU verification

`/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_apv3_server_head1470.py` — **9 passed**. Added cases cover result before a polling tick, load-time binding followed by a completed request with exited workers, incomplete worker binding, foreign process rejection and exact-unit stop, and inactive completion without a receipt. `/usr/bin/python3 grpo_workstation_lab/orchestration/apv3_server_head1470_monitor.py --preflight` — `ready: grpo-lab-apv3serverhead1470.service`. `/usr/bin/python3 -m py_compile grpo_workstation_lab/orchestration/apv3_server_head1470_monitor.py` passed.

No GPU, Docker, HTTP, model load or systemd unit was run for this repair. Independent review and the parent-owned exclusive GPU0/1/5 lease, resource gates and terminal audit remain required before any inference from a GPU result. A worker receipt alone does not prove that the instrumented PP3 head hook ran; the terminal audit must also check the head capture and API/FP32 score fields described in the first review. The original 183-action APV3 parity failure remains unresolved.
