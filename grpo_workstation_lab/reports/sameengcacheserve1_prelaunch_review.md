# SAMEENGCACHESERVE1 / fresh first-action prelaunch review

**Verdict: CONDITIONAL PASS for one bounded diagnostic first action.** This is a CPU source, manifest, and mocked-test review. It does not establish live six-rank heartbeat reliability, a successful chat/tool transition, training parity, or long-context support. The parent must make the live admission checks below and stop on any mismatch. No GPU, Docker, HTTP, or service job was started by this review.

## Frozen inputs inspected

| Item | SHA256 |
| --- | --- |
| `adapters/same_engine_server.py` | `a97931544c002ac7e49190898e1bd90b08709d8f94bf48c22513f8b8fdd1c6af` |
| `adapters/same_engine_cached_server_v1.py` | `e8a9ef5c8a3cc37cd6fe0d4e772cea071e07436b122c8b44a5531280c0f4ae59` |
| `experiments/SAMEENGCACHESERVE1/manifest.json` | `30b04f8450132cb9a2dc5ef01612f5ab1b150c8d7f1e80763d0aa87a8aa53e67` |
| `adapters/one_call_cached_actor.py` | `f500b1677be7dfb6f2084cb8241343b75546aeaca9bc29a5fc24b881dc91913c` |
| `adapters/one_call_cached_actor_v1.py` | `7ba4da078df808c5cfc1d30a21eba6067bfca9e7f5992534157c323ed503a544` |
| `experiments/SAMEENGRESET5FIRST1/manifest.json` | `220b7187ad150df0a38c9eae3d06c4dacec350286f83a87828ce736dcaccad8f` |
| `experiments/SAMEENGFIRSTACTION3/manifest.json` | `23b6e8696845d4c6285b710aa7f2fc6cd675898ea4fe06ad1796b2448bd2b6a0` |

All 12 server, two reset, and six actor source pins matched on-disk bytes. The actor manifest initially named the old `grpo-lab-sameengreset5first0.service` holder while pointing to the new FIRST1 reset; that version was a **FAIL** and was not admitted. The corrected manifest above names `grpo-lab-sameengreset5first1.service` in the command and lease dependency, and pins the fresh reset and bridge manifests. The actor command has no `--reuse-tokenize-from`; this attempt uses one normal fresh `/tokenize` request.

## Source and contract findings

- The prior bridge failed before chat because ranks 1–5 waited in an unmatched NCCL broadcast for about 600 seconds while rank zero waited for HTTP (`reports/sameengcacheserve0_terminal_audit.md`). The revised root loop handles one HTTP request or one-second idle timeout, then broadcasts one heartbeat if no chat attempt occurred. Workers consume heartbeat, generate, and stop commands in that order. A tokenize-only request returns to the loop and is followed by a heartbeat; a chat request broadcasts generate from its handler and suppresses the extra heartbeat. This fixes the observed *ordinary idle* collective-order defect in source and fake-dist tests. A client that connects and stalls inside request handling could still block rank zero; the localhost actor and admission deadline bound the intended path but this edge is not live-qualified.
- The versioned server shim pins the heartbeat source and invokes the existing cached bridge. The exact checkpoint, frozen 1,302-ID first input, zero adapter, sampling controls, 256-token output cap, score gates, and one-chat limit remain in the manifest. The handler requires tokenize before chat, freezes the raw chat request before generation, saves raw selected model and transformed sampling log probabilities separately, and rejects an extra chat attempt. These are only source checks until live receipts exist.
- The fresh reset command holds one task #5 container for 1,200 seconds under the existing bounded Docker helper: network disabled, 8-GiB memory, two CPUs, 256 PIDs, file-size bound, observed post-bootstrap HEAD and image/container identity, then owned cleanup. Its scheduler request reserves the single Docker slot; the actor borrows the held container without taking ownership and clears its handle in `finally`. No extra Docker slot or host Docker capability is granted to the model by the actor.
- The actor shim selects bridge1. Before chat, the actor validates the fresh receipt/holder identity, exact bridge lease and six worker PIDs/start ticks/GPU UUIDs/cgroup, rank-zero listener ownership, first prompt/messages/tools and token IDs, and immutable input freeze. It calls installed LiteLLM once with `num_retries=0`, requires one parsed bash action, executes one bounded tool action in the held container, and links the raw bridge body, generated token IDs, selected scores, parser result, and tool receipt. Failure records retain the stage and whether the model call may have started; no selective retry is authorized.
- The scheduler currently checks only the **first** whitespace-separated `uses_live_service` unit. In ACTION3 that is the fresh holder; actor `bridge_identity()` separately checks the exact bridge service/lease and worker process identity before tokenize and again before chat. The parent should still independently reconcile both live units at admission. This is a scheduler limitation, not a reason to bypass the actor's checks.

## CPU evidence and live admission

Command: `/home/kd/anaconda3/bin/python -m pytest grpo_workstation_lab/tests/test_same_engine_idle_heartbeat.py grpo_workstation_lab/tests/test_same_engine_cached_server.py grpo_workstation_lab/tests/test_one_call_cached_actor.py -q` → **14 passed**. The fake-dist test covers 700 idle heartbeats followed by generation and stop; it cannot prove a live NCCL run.

At launch, the parent must reconcile current leases and unrelated GPU use, start the exclusive six-GPU bridge1 service, confirm readiness and exact worker identity, then start a **new** one-slot FIRST1 holder. Admit ACTION3 only if its frozen manifest hashes still match, both units and the owned container are live, no prior bridge tokenize/chat or actor output exists, and **each** service and holder has at least `700 + 60 + 60 = 820` seconds actually remaining for HTTP, tool, and cleanup margin. The actor unit has an 800-second cap, one model call, one tool action, and zero infrastructure retries. Stop or skip if the real time margin closes. Preserve terminal logs and cleanup receipts on either outcome; do not treat a successful load or tokenize as a completed action or optimizer gate.
