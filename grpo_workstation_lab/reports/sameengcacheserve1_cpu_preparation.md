# SAMEENGCACHESERVE1 idle heartbeat CPU preparation

**Status:** CPU-prepared for independent review; no GPU, Docker, HTTP, or service run. The preceding SAMEENGCACHESERVE0 ended with an idle NCCL broadcast timeout: the terminal audit (`reports/sameengcacheserve0_terminal_audit.md`) records workers entering collective sequence 1000 while rank zero remained in its HTTP wait. This v1 candidate changes only that idle control loop and the actor's version selector. It cannot establish a successful model action, full episode, training update, or long-context qualification.

`adapters/same_engine_server.py` now sets the HTTP accept timeout to one second and broadcasts `{"op":"heartbeat"}` after each idle `handle_request()` return. Workers consume heartbeats and continue waiting in the same collective order. A chat handler broadcasts `generate` during `handle_request()`; rank zero skips the following heartbeat when the attempt is set. Stop remains the terminal command. The new `adapters/same_engine_cached_server_v1.py` points to the versioned `experiments/SAMEENGCACHESERVE1/manifest.json` and verifies twelve code pins before model load. The old manifest and artifacts are preserved. The separate `adapters/one_call_cached_actor_v1.py` selects bridge1's manifest and systemd unit while using the same frozen #5 FIRST zero-adapter policy and ordinary one `/tokenize` plus one chat path. The actor does not reuse ACTION1 tokenization for this fresh bridge.

`/home/kd/anaconda3/bin/python -m pytest grpo_workstation_lab/tests/test_same_engine_idle_heartbeat.py grpo_workstation_lab/tests/test_one_call_cached_actor.py -q` passed **12 CPU tests**. A fake distributed clock runs 700 idle seconds with matched heartbeats no more than one logical second apart, then delivers `generate` and `stop` in order; malformed heartbeat and prompt commands fail. The actor test selects bridge1 and mocks exactly one normal tokenize call. The additional unchanged bridge tests, excluding the historic bridge0 source-pin assertion, passed **10 tests**. `/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python` calling `same_engine_cached_server_v1.validate_code_pins()` returned `SAMEENGCACHESERVE1 1 12`.

The new manifest requests exclusive physical GPUs 0–5 and recorded UUIDs, 23/21 GiB peak estimates with 2 GiB/card reserve, 120 GiB host RAM estimate plus 40 GiB reserve, 16 CPU threads, 100 GiB disk headroom, port 8023, zero Docker slots, five-second telemetry, and an 1,800-second external cap. These are inherited estimates and require fresh admission by the parent. The frozen call is still 1,302 input IDs and at most 256 output IDs. A slow accepted HTTP client that stalls inside `handle_request()` is outside the one-second accept timeout; parent should admit only the controlled localhost actor and keep the external deadline. No long-context, optimizer, or rank-32 update claim follows from this CPU repair.

The parent must freeze a fresh reset-holder and actor manifest with the current v1 actor hashes, independently review the v1 bridge manifest/source and both leases, then decide whether to launch. No old bridge0 request or failed actor artifact should be overwritten or reused.

## Exact CPU-prepared files

- `grpo_workstation_lab/adapters/same_engine_server.py`: SHA256 `a97931544c002ac7e49190898e1bd90b08709d8f94bf48c22513f8b8fdd1c6af`
- `grpo_workstation_lab/adapters/same_engine_cached_server_v1.py`: SHA256 `e8a9ef5c8a3cc37cd6fe0d4e772cea071e07436b122c8b44a5531280c0f4ae59`
- `grpo_workstation_lab/experiments/SAMEENGCACHESERVE1/manifest.json`: SHA256 `30b04f8450132cb9a2dc5ef01612f5ab1b150c8d7f1e80763d0aa87a8aa53e67`
- `grpo_workstation_lab/adapters/one_call_cached_actor.py`: SHA256 `f500b1677be7dfb6f2084cb8241343b75546aeaca9bc29a5fc24b881dc91913c`
- `grpo_workstation_lab/adapters/one_call_cached_actor_v1.py`: SHA256 `7ba4da078df808c5cfc1d30a21eba6067bfca9e7f5992534157c323ed503a544`
- `grpo_workstation_lab/tests/test_same_engine_idle_heartbeat.py`: SHA256 `c579faa9e24c2d0185cfee4a26db5a10fc14f5acfadd80f6db3ad08ff7097d13`
- `grpo_workstation_lab/tests/test_one_call_cached_actor.py`: SHA256 `7b3af89c582d79fd525216a3b78ad81cb684331c2644410e71243aafd2b383ea`
