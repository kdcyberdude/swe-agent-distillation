# VLLM30V2NATURAL0 actor: independent CPU review

**Scoped verdict:** PASS the frozen-input and synthetic one-token join logic. **FAIL live-call admission by this actor alone:** the resident-worker hook, exact service/port/PID binding, external common deadline, and live receipts are still required. This review did not start a service, Docker environment, GPU process, or HTTP request.

## Reviewed bytes and CPU evidence

| Artifact | SHA256 |
| --- | --- |
| `adapters/vllm30_v2_natural_actor_v1.py` (current `urlopen` timeout 600 s) | `a92409ea3bc4cc0bb7df47a0fdf540f0abd20fbad86d17ac4b155eb92c02d8e0` |
| `tests/test_vllm30_v2_natural_actor_v1.py` | `39c717724c3432c2c6d57ae172079da21d5e3e6d3738ff123b10ee51be527112` |
| `adapters/vllm30_v2_capture_tap_v1.py` dependency | `c4c28bf740a62a68f3e3c309d111ba3eb5b90f736634a3d7b89da33b51a47057` |

`timeout 120s /usr/bin/python3 -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_natural_actor_v1.py -v` returned **4 tests OK in 0.002 s**. I also ran a read-only CPU fixture that placed one synthetic worker receipt and one terminal receipt in a temporary directory with deliberately different opaque internal (`opaque-worker`) and external (`external-http`) IDs, then called `actor.join` with a matching one-token HTTP body. It returned `complete_neutral_density`, token `[7]`, and the exact distinct IDs. This exercises the positive path missing from the actor's own four tests; it is **not** a resident-process or natural-generation result.

`frozen_requests()` rehashes the archived task #5 (`fastapi_14301`) first-call body (`a254863710f1acd276d60d715bff8198a1ba315ce22ae00951ff2e0d061f8dcf`) and input manifest (`51167e8f532a263a377768184b10f5d40c5db3474c56981ed0eb26ad251e444a`), verifies 1,302 integer prompt IDs against SHA `73ac79a2029f37039cd84ec4f7296758863979867087e93f0d8d7e93788d926e`, and checks the derived `/tokenize` body equals the archived one. It creates the natural chat request by changing only parsed field `max_tokens: 1024 → 1`. The resulting compact JSON body has SHA256 `6ba53ff61059e8279e3acd1be511219a89719e825cc953df1355e6ba206bc0bd`; the tokenize body has SHA256 `7ce1fde72c54aa4cf38cd43bb346b67ec40615f843fdccb99d2b214e770377b2`. The archived request already contains the neutral sampler fields, one nonstream choice, raw selected-logprob request and token-ID return controls. No forced replay token is added. `main()` requires live `/tokenize` to return exactly those 1,302 IDs and count before sending chat.

## Receipts and join

`post()` saves the exact compact request body with `O_EXCL`, mode `0600` and `fsync` **before** attempting HTTP. It saves the bounded raw response (≤8 MiB) and an fsynced HTTP status/header/body-hash receipt before JSON parsing or status validation. An HTTP error status retains raw response evidence then fails. Connection errors retain the request file and fail without retry. Oversized or interrupted response reads retain the request but no complete response receipt; parent logs should retain the exception. Existing files block re-execution, which prevents an accidental selective retry. The actor's two calls are `/tokenize` and `/chat/completions`; it makes no Docker/tool action.

`join()` requires exactly one worker step and one native terminal file and checks that each has a PID field. The V2 tap binder checks internal worker ID against the native terminal, maps it to the separate external HTTP ID, verifies one contiguous position, terminal/HTTP token IDs and finish reason, completion usage, finite selected raw score agreeing with HTTP within 1e-6, and equal model/sampling scores only for the witnessed neutral path. It requires the worker prompt hash and exactly one generated token. The final `natural_join.json` stores the binder result and hashes/names of the raw worker/terminal files with create-only/fsynced writing. Missing/duplicate receipts and mismatched IDs fail; the CPU positive fixture verifies the internal/external-ID case.

## Remaining live controls and limitations

1. The actor only tests `pid is not None`; it does **not** attest that worker/terminal PIDs belong to the current server cgroup, PP ranks, invocation ID, or actual HTTP listener. A parent monitor must bind all process starts, UUIDs, port `8023`, activation/import receipts, resident QAT and zero-adapter identity, and the HTTP response to one fresh owned service before accepting `natural_join.json`. The resident hook is being implemented separately and is not covered here.
2. The actor has two independent 600-second socket timeouts and no aggregate deadline. The 900-second experiment cap needs a parent-enforced common actor/server deadline, including a stop/cleanup rule, so a slow tokenize followed by slow chat cannot outlive the declared budget. Verify private experiment-root mode `0700`; the actor checks only that root/capture directories exist, while its files are `0600`.
3. The join proves a short synthetic path on CPU. A live one-token response, effective sampler state, terminal token, captured raw score, and resident checkpoint remain unobserved. No optimizer, K=6 episode, nonzero adapter, compaction, or 32,768-input plus 32,768-output qualification follows from this actor.

The parent should preserve failures and call this experiment a PASS only after a natural live worker/native/HTTP join and the separate service/resident/resource gates have complete receipts.
