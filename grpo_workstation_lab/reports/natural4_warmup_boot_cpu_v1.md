# NATURAL4 V5 CPU repair preparation — 2026-09-29

## Scope and finding

This is a CPU-only patch candidate. It does **not** create a NATURAL4 launcher, lease,
service unit, actor, monitor, or GPU authorization. NATURAL0–3 frozen bytes are unchanged.

NATURAL3 stopped before actor admission. Its first pre-attestor failed because the
project venv's Python 3.12 `time` module has no `CLOCK_BOOTTIME` attribute. Then the
vLLM 0.30 startup sampler warmup sent internal `_warmup_0_` through the staged worker.
That yielded three false external request receipts; the PP-last capture rejected its
intentionally nonneutral sampling settings. See
`reports/vllm30_v2_natural3_live_independent_evaluation.md` and its saved unit and
resident receipts. No SRE actor request or learner update occurred.

The installed `benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/warmup.py`
has SHA256 `423ac32d58fe008c228cfa223e4fcebfcf87e3463a9dbdf80a083c0578d73723`.
Lines 253–267 set prompt IDs `list(range(decode_query_len+1))`; 305–339 create
`_warmup_{i}_` with `SamplingParams.for_sampler_warmup()`; 439–462 finish those IDs.
For the observed NATURAL3 path, `_warmup_0_` had prompt `[0,1]` (count 2).
`vllm/sampling_params.py` SHA256
`f21efc98bf8ce8aab88eb67adb4207285e509a167d976e14d3e2e8282e024bea`
defines the nonneutral warmup values at 1283–1302. The V5 exception admits only
that one ID, exact prompt/prefill IDs, no multimodal/LoRA state, zero computed
tokens, and equality to the source-pinned `SamplingParams.for_sampler_warmup()`.
Other warmup-like IDs or changed parameters fail closed. This intentionally does
not generalize to a larger warmup batch or another vLLM version.

## New implementation

| New file | SHA256 | Purpose |
|---|---|---|
| `adapters/vllm30_v2_natural4_warmup_v1.py` | `714adcd90c033d205a71e7967b7a50ba693f6691fabdb51338602c079f4f219a` | Exact source-pinned warmup classification. |
| `adapters/vllm30_v2_resident_hook_v5.py` | `f598b761290543a55625e6b0cd176fc44ad9d1d73c1a15bb6b63265ed1e9d888` | Checks resident/zero LoRA before warmup, suppresses actor request receipt, requires registered finish and rechecks selected resident bytes. Ordinary request and post-request receipt path remain V4-equivalent. |
| `adapters/vllm30_v2_capture_tap_v2.py` | `f4430d6c71cbd03272a130c8fee74258c504c6771a489747587f1d050ff43988` | No worker token receipt for exact registered warmup; native output-processor terminal rejects internal IDs. Ordinary neutral sampling path stays strict. |
| `adapters/vllm30_v2_natural4_patch_v5.py` | `24dab2183d131dfddc7b69b3e57d295944e86d3adc595d8a20b85503c4d5d5d8` | Pinned renderer from frozen V4 staged sources. |
| `adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py` | `84d58f2755efd8d81a76a3b60482541661a6facb75ce73e278173136e05b41dc` | V5 hook/tap imports and internal postprocess trigger. |
| `adapters/vllm30_v2_capture_staged_v5/vllm/v1/engine/output_processor.py` | `18bf47afbca4ab7f89a7465b69c57b0199a49b1302389e56a57db1e4b326f259` | V5 native-terminal import. |
| `adapters/vllm30_v2_activation_v5.py` | `83882b89ea99a21f9aefc3abb5738b95868de670588d184368c6ae8b733f0503` | Pins original/staged vLLM, helpers, warmup and sampling-param sources. |
| `adapters/vllm30_v2_activation_site_v5/sitecustomize.py` | `da52fcd85f3b37d4531eef434c35aafabbdf7fa2223bea682e7bbcd2719537f5` | Opt-in V5 import activation. |
| `adapters/vllm30_v2_natural4_boot_clock_v1.py` | `a88fe3af517289800f51e842459b052fb831df6d5250170481184eb33c053771` | Linux `clock_gettime_ns(7)` conversion for `/proc/PID/stat` start ticks. |
| `adapters/vllm30_v2_natural4_live_witness_patch_v1.py` | `f0cd2fb9171e3600a2eb20721d33533d48d50810a717e3e5993b3980783d5922` | Pinned CPU render of the NATURAL3 witness clock fix; must be rebound to a fresh NATURAL4 service before use. |
| `tests/test_vllm30_v2_natural4_warmup_v1.py` | `f701038bc1717bdd0a63c8b82411eb3aa3925be8c4f2526176b2cd4dc54bef6f` | Seven focused CPU tests. |

The V5 hook still calls the frozen `vllm30_v2_resident_identity_v3` model/config,
QAT/Marlin and selected-checkpoint-byte guards, still validates zero adapter
before adding a request, and still rechecks selected bytes at actor finish.
Warmup finish also rechecks those selected bytes but writes no actor receipt.
This is partial resident identity evidence, not whole-model equivalence.

## CPU evidence

Command: `benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural4_warmup_v1 -q`

Result: **7 tests passed in 9.675 s**. The tests construct real installed
`SamplingParams.for_sampler_warmup()`, simulate all resident/tap prefill,
postprocess and finish hooks, and verify no request/worker/post/native receipt
for the exact internal warmup. They reject changed IDs/params, nonzero LoRA,
unregistered warmup completion, and warmup at the external terminal. Ordinary
neutral external registration still emits its request receipt; nonneutral
external sampling remains rejected. An isolated child process with
`CUDA_VISIBLE_DEVICES=''` and the V5 sitecustomize loaded both actual staged
vLLM modules and emitted one activation plus two import receipts with the same
PID/boot/invocation. This tests imports, not a live model or generation.

Linux headers `/usr/include/linux/time.h:54` and
`/usr/include/x86_64-linux-gnu/bits/time.h:60` define `CLOCK_BOOTTIME=7`.
Both `/usr/bin/python3` and the project venv accepted `clock_gettime_ns(7)`
on this host. In the latest local check, `/usr/bin/python3` exposed the named
constant while the project venv did not; the fix uses numeric Linux UAPI ID 7
in both. The test checks the conversion arithmetic and renders the pinned
clock replacement into the prior witness source without changing it.

## Next blockers and cost

This patch is **not runnable as NATURAL4**. A fresh-ID launch package must bind
the V5 activation/staged/helper SHAs and clock-fixed witness to a new unit,
artifact root, preflight, admission, actor, monitor, exact stop controls, and
create-only result files. An independent evaluator must review those exact
bytes before any GPU lease. The one-token task call, complete all-PP resident
and post-request proof, then actual GRPO remain unverified. A larger or changed
internal warmup (for example `_warmup_1_`) is deliberately a stop condition.

Measured NATURAL3 cost: ~202 s reserved on three RTX 5090s, about 606 reserved
5090 GPU-seconds, with no actor call. The frozen 900 s three-GPU service cap
would allow at most 2700 reserved 5090 GPU-seconds in a comparable attempt,
plus any separately authorized setup. These are prior measurement and a cap,
not an ETA or a NATURAL4 performance estimate. The SGLang exact-QAT path also
remains CPU-gated by its separate full-attention geometry mismatch report.
