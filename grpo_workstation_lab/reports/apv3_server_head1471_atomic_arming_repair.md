# APV3SERVERHEAD1471 atomic arming repair (CPU only)

The first independent 1471 prelaunch review rejected the arming publication race: `open('x')` made final `arm.json` visible before JSON completion. That version was never GPU launched. This in-place revision affects only the never-launched 1471 package; the rejected source hashes remain in `apv3_server_head1471_prelaunch_review.md`, and launched 1470 artifacts are unchanged.

The actor now writes the complete arming row to an exclusive same-directory temporary file, flushes and fsyncs it, then creates `arm.json` with a no-overwrite hard link. It fsyncs the directory and removes the temporary name, including after a duplicate-path failure. The worker hook reads only final `arm.json`, so during a partial temporary write it sees absence and delegates warmup unchanged; after publication it sees a complete row and applies the strict one-request checks. The main still publishes only after `LLM()` returns and before `engine.generate`.

| Revised artifact | SHA256 |
| --- | --- |
| `adapters/apv3_server_head1471.py` | `b374af755c803af9053ac0274afe003b12360e5c6724cad3e3fc3b7a8431fef2` |
| `tests/test_apv3_server_head1471.py` | `8a04644cefb366309d23879ace244894c7c4ca09ce306bffe407ce1e9f934722` |
| `experiments/APV3SERVERHEAD1471/manifest.json` | `703e694da8cab75beb41863d790ea07281b94e8337a63c10adf94f689b2a4a88` |
| `experiments/APV3SERVERHEAD1471/external_controls_plan.json` | `0508da766e70952ce7914a92975427b157fbcbf8b629649a8fb05fae21a0fe19` |

The hook, sitecustomize, monitor and installed source pins are unchanged from the first 1471 review. The manifest pins the revised actor; the plan pins the revised manifest and its unchanged exact lease, GPU, monitor and telemetry commands. The new experiment root still contains only manifest and plan.

`/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_apv3_server_head1471.py` — **12 passed**. Added concurrent tests pause before hard-link publication and during a partial temporary JSON write; both observe an absent final arm path, then a complete valid receipt after release. Duplicate publication fails and cleans its temporary file. `/usr/bin/python3 grpo_workstation_lab/orchestration/apv3_server_head1471_monitor.py --preflight` — `ready: grpo-lab-apv3serverhead1471.service`. System Python compilation of actor, hook and monitor passed.

Independent re-review must verify exact source/control pins and the arming publication sequence. Parent admission remains an exclusive fresh 3×5090 GPU0/1/5 lease under 1,800 seconds, zero swap, ≥2 GiB selected-card physical reserve and five-second telemetry; terminal acceptance still requires exact unit/worker binding, valid arming/head/result receipts, one request and matching API/head raw score. This remains a one-factor prefill diagnostic; the 183-action parity failure and optimizer gate remain unresolved. No GPU, Docker, HTTP, systemd unit or model load was run for this repair.
