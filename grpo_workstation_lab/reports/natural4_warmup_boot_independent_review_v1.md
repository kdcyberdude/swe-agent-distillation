# NATURAL4 V5 independent CPU review

**Verdict: PASS for the scoped CPU repair; NOT a live-run admission.** I reviewed the source-pinned internal sampler warmup exception and Linux boot-clock fallback without editing implementation or launching a GPU, Docker container, or service. The seven focused tests passed with CUDA hidden. An additional nine malformed/foreign request cases failed closed in both the classifier and PP-last registration. This supports preparing a fresh, bounded NATURAL4 launch package; it does not prove that startup warmup, actor capture, or a real task call will finish.

## Independent evidence

- Command: `CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural4_warmup_v1 -q` from the project root. Result: **7 tests, OK, 9.877 seconds**. The tests cover source/overlay pins, isolated staged imports, warmup receipt suppression and finish, foreign IDs/params, zero adapter, ordinary neutral sampling, and numeric Linux clock ID 7.
- Separate `CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python - <<'PY' ... PY` fault probe constructed installed `SamplingParams.for_sampler_warmup()` and tested nine variations: `_warmup_99_`, `_warmup_0_x`, an ordinary ID with warmup params, the warmup ID with neutral params, altered prefill IDs, nonzero computed tokens, multimodal features, pooling params, and a LoRA request. `classify_request` and PP-last `register` raised `ValueError` for each. An unregistered internal ID, mixed warmup/external postprocess batch, and external native-terminal warmup also raised. Output: `classifier_and_tap_reject 9`, `known_single_id_and_terminal_guards_pass`.
- Installed `vllm/v1/worker/gpu/warmup.py` SHA256 `423ac32d58fe008c228cfa223e4fcebfcf87e3463a9dbdf80a083c0578d73723` constructs `_warmup_{i}_` requests with prompt `list(range(decode_query_len + 1))`, `SamplingParams.for_sampler_warmup()`, then finishes those request IDs. Installed `vllm/sampling_params.py` SHA256 `f21efc98bf8ce8aab88eb67adb4207285e509a167d976e14d3e2e8282e024bea` sets intentionally nonneutral controls. The frozen NATURAL3 contract has `max_num_seqs: 1`; the source's `num_reqs = min(max_num_seqs, ...)` limits this warmup to at most one request in that configuration. NATURAL3 observed `_warmup_0_` with `[0,1]` on the real workers.
- Compared V5 resident hook against frozen V4 and V2 capture tap against V1 with `diff -u`. The new warmup path sits after resident/process/zero-adapter checks, writes no `request-*.json`, and requires registered finish plus selected-resident recheck. The PP-last tap suppresses a worker receipt only for the registered single internal ID; a warmup-like external terminal raises. The ordinary neutral one-choice raw-logprob check, worker score capture, and HTTP/native join remain in the prior path. The staged worker's postprocess gate now invokes this tap when only the warmup ID has been registered.
- `vllm30_v2_natural4_live_witness_patch_v1.py` renders the clock replacement against frozen NATURAL3 witness SHA `3aa076db2575b1a907c4d9f110bbb65c769ce0a2e08f8677cbadcf0754f46ff1`. The new helper uses Linux `clock_gettime_ns(7)`, validated in both `/usr/bin/python3` and the project venv; this removes the observed missing-attribute failure. This is a CPU arithmetic/import check, not a live pre-attestation result.

## Exact reviewed bytes

| File under `grpo_workstation_lab/` | SHA256 |
|---|---|
| `adapters/vllm30_v2_natural4_warmup_v1.py` | `714adcd90c033d205a71e7967b7a50ba693f6691fabdb51338602c079f4f219a` |
| `adapters/vllm30_v2_resident_hook_v5.py` | `f598b761290543a55625e6b0cd176fc44ad9d1d73c1a15bb6b63265ed1e9d888` |
| `adapters/vllm30_v2_capture_tap_v2.py` | `f4430d6c71cbd03272a130c8fee74258c504c6771a489747587f1d050ff43988` |
| `adapters/vllm30_v2_natural4_patch_v5.py` | `24dab2183d131dfddc7b69b3e57d295944e86d3adc595d8a20b85503c4d5d5d8` |
| `adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py` | `84d58f2755efd8d81a76a3b60482541661a6facb75ce73e278173136e05b41dc` |
| `adapters/vllm30_v2_capture_staged_v5/vllm/v1/engine/output_processor.py` | `18bf47afbca4ab7f89a7465b69c57b0199a49b1302389e56a57db1e4b326f259` |
| `adapters/vllm30_v2_activation_v5.py` | `83882b89ea99a21f9aefc3abb5738b95868de670588d184368c6ae8b733f0503` |
| `adapters/vllm30_v2_activation_site_v5/sitecustomize.py` | `da52fcd85f3b37d4531eef434c35aafabbdf7fa2223bea682e7bbcd2719537f5` |
| `adapters/vllm30_v2_natural4_boot_clock_v1.py` | `a88fe3af517289800f51e842459b052fb831df6d5250170481184eb33c053771` |
| `adapters/vllm30_v2_natural4_live_witness_patch_v1.py` | `f0cd2fb9171e3600a2eb20721d33533d48d50810a717e3e5993b3980783d5922` |
| `tests/test_vllm30_v2_natural4_warmup_v1.py` | `f701038bc1717bdd0a63c8b82411eb3aa3925be8c4f2526176b2cd4dc54bef6f` |

## Admission and priority

NATURAL4 has **no fresh launcher, unit, manifest, lease, or actor controls**. Before a live request, render and independently review a fresh-ID package that binds these hashes and the clock-fixed witness, reconfirm current resources/leases, and keep the bounded one-token diagnostic and exact stop path. A live result must show pre-attestation after warmup, no warmup actor/worker/native receipts, all-PP selected-resident checks, and one real frozen task token. Any unexpected warmup shape is a fail-closed stop, not permission to widen the exception on the running unit.

A single additional bounded lease is technically worth **considering**, since NATURAL3 loaded the checkpoint on all PP workers, passed selected-byte checks, and used no swap or OOM while both subsequent blockers are localized. Its measured reservation was 202.102 seconds × three RTX 5090s, or 606.307 reserved GPU-seconds, with no natural token. Another launch should be scheduled only after comparison with the pending distinct GPU candidate and exact-byte live admission; this CPU pass alone does not override the current cost prune. Real K=6 verifier reward, rank-32 update, resume, evaluation, compaction, and 32,768-input plus 32,768-output qualification all remain open.
