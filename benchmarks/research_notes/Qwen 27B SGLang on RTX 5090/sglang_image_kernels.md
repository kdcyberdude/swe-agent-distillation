# SGLang image, version and kernel configuration for Qwen3.8-27B on one RTX 5090 (sm_120)

Research date: 2026-11-27. Nothing was run locally. Every claim below cites a source. Where a source is a community repo or blog, it is marked as such.

## Q1. Which lmsysorg/sglang tags support sm_120, and what does the official cookbook recommend?

### Takeaway
No tag is named for the 5090 or sm_120. Release images from v0.5.21 onward (`lmsysorg/sglang:v0.5.21` through `v0.5.23`) are CUDA 13 builds. Qwen3.8 dev tags also exist: `dev-qwen38-27b-dflash2` and `dev-cu13-qwen38-27b-dflash2`, from 2026-08-22, are the ones the cookbook's RTX 5090 cells reference. The official Qwen3.8-27B cookbook has verified RTX 5090 cells. They use NVFP4 weights, `--attention-backend flashinfer`, `--kv-cache-dtype fp8_e4m3`, and a drafter. DFlash2 is the fastest option on this card.

### Cited Findings
- **Release images.** v0.5.23 (02 Nov) ships `lmsysorg/sglang:v0.5.23`, labelled "NVIDIA (CUDA 13)". v0.5.22 (19 Oct) and v0.5.21 (02 Oct) follow the same pattern. No `-cu130` suffix appears on these tags. — [SGLang releases](https://github.com/sgl-project/sglang/releases)
- **CUDA 12 retired.** v0.5.20 (18 Sep 2026) retired the CUDA 12 lane, so v0.5.19 (5 Sep 2026) is the last release with `-cu12x` images. — [v0.5.20 release](https://github.com/sgl-project/sglang/releases/tag/v0.5.20); [eurokommerz SM120 guide (third party)](https://eurokommerz.at/blog/blackwell-rtx-sm120-software-support/)
- **Qwen3.8 tags on Docker Hub, with last-updated dates:**
  - `qwen38` and `qwen38-cu129` (2026-08-12)
  - `qwen38-27b` and `qwen38-27b-cu129` (2026-08-14)
  - `dev-qwen38-27b-dflash2`, `dev-cu13-qwen38-27b-dflash2` and `dev-cu12-qwen38-27b-dflash2` (2026-08-22)
  - `qwen38flashnext` and `dev-cu13-qwen38-next-local` (Sept). These are for the Flash-Next MoE model, not the 27B.
  - `qwen38-fn-gb300-*` and `qwen38-fn-rubin-*` (Nov). These target Flash-Next on GB300 and Rubin.
  - No tag contains `5090`, `sm120`, `blackwell` or `b200`.

  — [Docker Hub tags API, name=qwen38](https://hub.docker.com/v2/repositories/lmsysorg/sglang/tags?page_size=100&name=qwen38)
- **Current nightlies.** These are `nightly-dev-cu13-YYYYMMDD-<sha>` (latest seen: `nightly-dev-cu13-20261122-e96e9675`), `dev-cu13` (2026-11-22), and a new `nightly-cu134-*` lane (latest seen: `nightly-cu134-20261122-3117f58`). — [Docker Hub tags API](https://hub.docker.com/v2/repositories/lmsysorg/sglang/tags?page_size=100&ordering=last_updated)
- **Cookbook dev tag.** The cookbook's rtx5090, rtx6000 and dgx-spark cells reference `lmsysorg/sglang:dev-qwen38-27b-dflash2`. — [Qiita write-up (community)](https://qiita.com/engchina/items/d37f3169be4da2d31548)
- **Cookbook page.** An official SGLang page exists: "Qwen3.8 27B". It generates launch commands from a card-plus-precision Deploy panel, and the panel output was not captured in text. Its generic image is `lmsysorg/sglang:latest`, and it names validation release "v0.5.19". — [SGLang cookbook: Qwen3.8-27B](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- **Cookbook rules for SM120/SM121 (RTX PRO 6000, RTX 5090, DGX Spark):**
  - Use `--attention-backend flashinfer`. `trtllm_mha` is SM100-only.
  - `--kv-cache-dtype fp8_e4m3` is pinned on every recipe.
  - Parsers: `--reasoning-parser qwen3 --tool-call-parser qwen3_coder`.
  - `--mamba-ssm-dtype` is always set explicitly, to `float32` or `bfloat16`.
  - `--chunked-prefill-size 2048`.

  — [SGLang cookbook: Qwen3.8-27B](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- **Cookbook on 32 GB memory.** FP8 weights (~28.5 GB) are "not serviceable beyond bs≤2 on 32GB cards", and NVFP4 (~16.5 GB) is recommended. — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- **Cookbook speculative-decoding variants:**
  - MTP: `--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`. `NEXTN` is an alias.
  - DSpark: `--speculative-algorithm DSPARK --speculative-draft-model-path RadixArk/Qwen3.8-27B-DSpark`. It takes no `--speculative-num-draft-tokens`.
  - DFlash2: `--speculative-algorithm DFLASH --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 --speculative-num-draft-tokens 8`.

  — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- **Cookbook `--mem-fraction-static` values for the RTX 5090:**
  - Non-speculative: 0.90.
  - EAGLE/MTP: 0.93 at bf16, 0.94 at fp32. The page also says 0.92 at bf16 elsewhere, an internal inconsistency it does not resolve.
  - DSpark: 0.88 at bf16, 0.91 at fp32, 0.92 with the dense-lm_head export. The last two also lower chunked prefill to 1024 and 512.
  - DFlash2: 0.91, with `--chunked-prefill-size 1024`, because "a 2048-token chunk's activations do not" fit at 0.91.
  - DFlash2 High-Throughput: fp32 with the FP4-head export, 0.895 plus `--mamba-full-memory-ratio 10`.
  - DFlash2 Low-Latency: fp32 is "out of reach" on this card.

  — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- **Cookbook best RTX 5090 result.** DFlash2 at bf16 posts a 4.92 ms median TPOT (about 203 tok/s) at an accept length of 4.29, "the best result on this card". Without speculation, the KV capacity is 97,280 tokens at bf16 SSM state versus 68,588 at fp32. — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- **Day-0 official claim.** 206.1 tok/s decode on a single RTX 5090 with NVFP4 plus DSpark. — [SGLang on X](https://x.com/sgl_project/status/2088281320422322413) (the post text was read through search snippets because the page returned 402)
- **HF model card.** It shows only a generic `lmsysorg/sglang:latest` launch and says "use the latest framework versions". It has no 5090 section. — [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)
- **RadixArk NVFP4 checkpoint.** Made with ModelOpt in mixed W4A4:
  - NVFP4 (group size 16): MLP gate, up and down projections, and `lm_head`.
  - FP8: attention weights.
  - BF16: MTP and vision tensors.
  - The card's own example is TP4 on GB300 with NEXTN.

  — [RadixArk/Qwen3.8-27B-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4)

### Inferences
- **Best image for decode speed: `lmsysorg/sglang:v0.5.23`.** It is the newest stable CUDA 13 release, and it contains the Sept–Oct fixes listed in Q4 that the August `dev-qwen38-27b-dflash2` tag predates: the SM120 FlashInfer GDN fp32-state fix and the DFlash2 and mamba spec fixes. The fallback is the cookbook's `dev-cu13-qwen38-27b-dflash2`, which is the tag the RTX 5090 cells were verified on. Benchmark both rather than assume. This choice is inferred from changelogs and has not been measured.
- BF16 weights (~54 GB) cannot fit on 32 GB. FP8 (~28.5 GB) leaves almost no KV and state room. So NVFP4 (`RadixArk/Qwen3.8-27B-NVFP4`) is effectively mandatory for fast single-GPU decode.
- If training or evaluation needs BF16 numerics, that is a quality tradeoff to flag to the owner.
- **Candidate launch command for fastest single-request decode.** It is assembled from the cookbook's DFlash2 cell and the darksidewalker repo. The cookbook's exact panel output was not captured, so verify it against the live Deploy panel.
  ```
  docker run --gpus '"device=<UUID>"' --ipc=host --shm-size 32g -p 30000:30000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface lmsysorg/sglang:v0.5.23 \
    sglang serve --model-path RadixArk/Qwen3.8-27B-NVFP4 --trust-remote-code \
      --attention-backend flashinfer --kv-cache-dtype fp8_e4m3 \
      --mamba-ssm-dtype bfloat16 --mamba-radix-cache-strategy extra_buffer_lazy \
      --speculative-algorithm DFLASH --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 \
      --speculative-num-draft-tokens 8 \
      --mem-fraction-static 0.91 --chunked-prefill-size 1024 \
      --max-running-requests 1 --context-length 80000 \
      --reasoning-parser qwen3 --tool-call-parser qwen3_coder
  ```
  Add `--language-only` (or the equivalent) only if the image supports skipping the vision tower. This was not verified.

### Gaps
- The exact verbatim commands from the cookbook's Deploy panel for the RTX 5090 were not captured, because the panel is generated by JavaScript.
- No source confirms which image tag the cookbook's "v0.5.19 validation" used on the 5090, or whether v0.5.23 reproduces the cookbook's 4.92 ms TPOT.
- I did not find whether SGLang has a flag to skip loading the vision tower for Qwen3.8-27B.

## Q2. Which attention and linear-attention (GDN) kernels and backends work on sm_120?

### Takeaway
On sm_120 the full-attention layers should use `flashinfer`, or `triton` as a fallback. `trtllm_mha` is decode-only for hybrid GDN on SM120. fa3 is SM90-only. FA4 is not a supported SGLang backend on SM120. The DeltaNet layers run on separate kernels selected by `--linear-attn-backend`, with per-phase overrides `--linear-attn-prefill-backend` and `--linear-attn-decode-backend`. The default is `triton`. FlashInfer CuTe-DSL GDN kernels for SM120 now exist in FlashInfer 0.7.x.

### Cited Findings
- **SGLang attention docs for hybrid GDN:**
  - FlashInfer: "allowed on SM120 for prefill and full attention".
  - Triton: allowed on SM120.
  - TRTLLM MHA: "decode-only on SM120".
  - FA4: listed for hybrid GDN only on SM100, with page size 128 only and no FP8 KV.
  - XQA is the TRTLLM MHA decode path for SM90/SM120, best with page size 64.
  - If any backend is `trtllm_mha`, speculative decoding supports only topk=1.

  — [SGLang attention backend docs](https://docs.sglang.io/docs/advanced_features/attention_backend)
- **Linear-attention flags.** `--linear-attn-backend` defaults to `triton`, and `--linear-attn-prefill-backend` and `--linear-attn-decode-backend` override it per phase. GDN kernel families:
  - Triton: decode, prefill and spec verify.
  - CuTe DSL: decode only, CUDA only.
  - FlashInfer: decode, prefill and spec verify on SM90/SM100/SM103. Tree verify falls back to Triton.
  - FlashInfer is auto-selected for GDN prefill only on SM100/SM103 with CUDA 13+.

  — [SGLang attention backend docs](https://docs.sglang.io/docs/advanced_features/attention_backend)
- **FlashInfer SM120 GDN kernels.** FlashInfer rewrote GDN from CUTLASS C++ to CuTe-DSL. It added an SM120 fused delta-rule prefill (PR #3479) and SM120 context-parallel prefill (0.7.0, PR #3659). FlashInfer v0.7.4 adds SM120 CuTe-DSL ReplaySSM GDN MTP decode kernels (PR #7536). — [flashinfer #3491 megathread](https://github.com/flashinfer-ai/flashinfer/issues/3491); [flashinfer PR #3479](https://github.com/flashinfer-ai/flashinfer/pull/3479); [flashinfer PR #7536](https://github.com/flashinfer-ai/flashinfer/pull/7536); [FlashInfer v0.7.4 release](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.4)
- **SM120 state dtype.** On SM120, FlashInfer GDN prefill keeps the state in fp32 with casts around the kernel. — [flashinfer-gdn-rs (third party)](https://github.com/mixlayer/flashinfer-gdn-rs)
- **FA4 on SM120:**
  - Spheron and a GitHub investigation say SM120 lacks the TMEM that FA4 depends on.
  - An Aug 2026 flash-attention issue says an `flash_fwd_sm120.py` CuTe kernel exists, but paged KV and num_splits block serving.
  - A Hugging Face build bundles six unmerged PRs to make FA4 work on SM120.
  - Conclusion: not production-ready in SGLang.

  — [FA4 on 5090 gist](https://gist.github.com/solatticus/aab6ec3a0436748b021cbbdd12e8c739); [Dao-AILab issue #2307](https://github.com/Dao-AILab/flash-attention/issues/2307); [SecondNatureComputing/flash-attn-4-sm120](https://huggingface.co/SecondNatureComputing/flash-attn-4-sm120); [Spheron FA4 guide](https://www.spheron.network/blog/flashattention-4-blackwell-gpu-cloud-guide/)
- **fa3 and trtllm_mha.** fa3 is SM90-only and trtllm_mha is SM100-only. — [Qiita (community)](https://qiita.com/engchina/items/d37f3169be4da2d31548); [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- **v0.5.19 added an `fmha_v2` attention backend for SM90/120**, about 15% faster than FA3 at the kernel level (#23112). The attention docs do not list it for hybrid GDN. — [v0.5.19 release](https://github.com/sgl-project/sglang/releases/tag/v0.5.19); [attention docs](https://docs.sglang.io/docs/advanced_features/attention_backend)
- **SM120 perf plan (#19637, closed Oct 2026):**
  - XQA was enabled for SM90/SM120 (#17115).
  - FlashInfer was re-enabled for full attention in hybrid models and for GDN target_verify (#20604).
  - "only `xqa` MHA can support [spec V2 overlap] for SM120".
  - The default SM120 FP4 GEMM backend is `flashinfer_cudnn` (#20047).
  - Maintainers moved key SM120 kernels from Triton to CUTLASS and cute-dsl.
  - On Qwen3.6-27B-FP8 with an RTX PRO 5000, the FP8 blockwise GEMM backend `cutlass` (375 tok/s) beat `triton` (344) and `flashinfer_cutlass` (296).

  — [sglang #19637](https://github.com/sgl-project/sglang/issues/19637)
- **NVFP4 GEMM backend.** `auto` selects `flashinfer_cutlass` on SM120, which conflicts with #19637's `flashinfer_cudnn` default. The third-party guide's reading may be older. `nvfp4_online` is SM100/SM103-only. — [eurokommerz (third party)](https://eurokommerz.at/blog/blackwell-rtx-sm120-software-support/)
- **FlashInfer MTP planning.** FlashInfer MTP needs a FlashInfer build whose prefill `plan` accepts `uniform_q_len` (newer than 0.6.15.post1). Otherwise use `--attention-backend triton` for spec runs. — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)

### Inferences
- **Recommended:**
  - Full attention: `--attention-backend flashinfer`.
  - GDN: `--linear-attn-decode-backend flashinfer` (CuTe-DSL SM120 kernels, if the image's FlashInfer is ≥0.7.x) and `--linear-attn-prefill-backend triton`. This is the known-good SM120 combination from #36532; see Q4.
  - The `fmha_v2` and XQA (`trtllm_mha` decode) paths are possible A/B candidates for decode, but neither is documented as tested with this model on the 5090.

### Gaps
- No source states the SM120 default for `--attention-backend` when the flag is unset. Always pass it explicitly.
- No source states which FlashInfer version ships in `v0.5.23` or in `dev-cu13-qwen38-27b-dflash2`.
- No source gives the full list of accepted values for `--linear-attn-backend` (`triton`, `flashinfer` and `cutedsl` are implied).

## Q3. KV cache dtype, mamba state flags, memory, CUDA graphs and context length for 32 GB

### Takeaway
- KV cache: `--kv-cache-dtype fp8_e4m3`, which the cookbook pins on every recipe.
- SSM state: `--mamba-ssm-dtype bfloat16`. This gives more KV room and the fastest DFlash2. Use fp32 if exact spec state matters.
- `--mamba-radix-cache-strategy extra_buffer_lazy`.
- `--chunked-prefill-size` of 1024–2048, never 8192.
- `--max-running-requests 1`.
- Context length: about 80K with DFlash2, ~97K without speculation.

### Cited Findings
- **KV dtype.** `--kv-cache-dtype fp8_e4m3` is pinned on every cookbook recipe. — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- **NVFP4 KV cache on SM12x is experimental.** LMSYS (16 Sep 2026) measured, for Qwen3.8-27B with NVFP4 KV versus FP8 KV: −0.31 GSM8K, −1.01 GPQA-Diamond, and 76.20% versus 77.80% on SWE-bench Verified. — [eurokommerz (third party)](https://eurokommerz.at/blog/blackwell-rtx-sm120-software-support/)
- **Community NVFP4-KV recipe.** A patched SGLang 0.5.20 with NVFP4 KV and DFlash2 reports 303 tok/s at 8K prompt, 341 at 32K and 239 at 260K. Conditions: thinking off, synthetic coding task. — [satellitedown/qwen-27b-5090-nvfp4-kv (community)](https://github.com/satellitedown/qwen-27b-5090-nvfp4-kv)
- **Cookbook state and pool notes:**
  - bf16 versus fp32 SSM state means 97,280 versus 68,588 KV tokens without speculation.
  - `--enable-linear-replayssm-spec` warns of state drift when `--mamba-ssm-dtype` is not fp32, and the bf16+EAGLE cells run with that warning.
  - `--mamba-radix-cache-strategy extra_buffer_lazy` lowers state slots from 5 to 4.
  - The default `--mamba-full-memory-ratio` of 0.9 "over-provisions the KV pool and silently clamps concurrency". Draft rows pin `--max-total-tokens` and a measured `--mamba-full-memory-ratio`.
  - Check the `max_running_requests` line in the server log after boot.

  — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- **Prefill chunk size.** With 8192-token chunks, hybrid GDN prefill stalls decode "~600ms at a time", so keep chunks ≤2048. — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B). Independently, in one 5090 test an 8192-token chunk dropped decode from ~109 to 19 tok/s, while 2048 kept decode flat and raised prefill to ~9,081 tok/s. — [suhailmohebi (community)](https://suhailmohebi.com/insights/rtx-5090-llm-serving/)
- **darksidewalker 5090 preset (community).** Image: `lmsysorg/sglang:nightly-dev-cu13-20260830-a1fe4e30`. Flags:
  - `--context-length 80000`
  - `--mem-fraction-static 0.90`
  - `--max-mamba-cache-size 8`. It was raised from 5 because eviction-recompute stalls dropped decode to 3–14 tok/s in long multi-turn sessions.
  - `--kv-cache-dtype fp8_e4m3`, `--attention-backend flashinfer`, `--mamba-ssm-dtype bfloat16`
  - `--mamba-radix-cache-strategy extra_buffer_lazy`, which gives about 5,863 more pool tokens than eager `extra_buffer`
  - `--max-running-requests 1`, `--chunked-prefill-size 2048`

  The KV pool is ~90,663 tokens. Measured DFlash2 decode is a median of 221 and a peak of 277 tok/s. DSpark gives a median of 126. — [darksidewalker repo (community)](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)
- **Other community numbers on 5090 + NVFP4, 1 request, 32K cap.**

  | Setup | Decode (tok/s) | Mean accepted length |
  |---|---|---|
  | SGLang DFlash2 | 139.7 | 2.95 |
  | SGLang DSpark v2 | 110.2 | 2.05 |
  | vLLM, no speculation | 84.5 | none |

  — [suhailmohebi (community)](https://suhailmohebi.com/insights/rtx-5090-llm-serving/). A calibrated NVFP4 DFlash2 draft reaches 228 tok/s and raises KV context from 90K to 130K tokens. — [maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal (community)](https://huggingface.co/maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal)
- **Max running requests.** With a speculative algorithm set and no `--max-running-requests`, SGLang resets it to 48, which can OOM at startup. — [Qiita (community)](https://qiita.com/engchina/items/d37f3169be4da2d31548)
- **Overlap scheduler.** `--mamba-radix-cache-strategy no_buffer` silently disables the overlap scheduler. — [Qiita (community)](https://qiita.com/engchina/items/d37f3169be4da2d31548)
- **Native context and YaRN.** The native context is 262,144 tokens. YaRN to 1M needs `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` plus `--json-model-override-args`. — [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)

### Inferences
- For fastest single-request decode, use bf16 SSM state, FP8 KV, DFlash2, `--max-running-requests 1`, and a context of 64K–80K.
- For long agentic contexts, consider the experimental NVFP4 KV only after checking quality, given the 1.6-point SWE-bench Verified drop.
- `--cuda-graph-max-bs` can be small (for example 1–4) at `--max-running-requests 1`, saving capture memory. No source pins a value for the 5090.

### Gaps
- No source covers `--cuda-graph-max-bs`, `--enable-torch-compile` or `--enable-hierarchical-cache` for this model on the 5090.
- `fp8_e5m2` versus `fp8_e4m3` was not compared for this model.

## Q4. Known sm_120 / RTX 5090 bugs and regressions, with workarounds

### Takeaway
- The Docker images avoid the wheel-install JIT breakage on sm_120.
- Pin the attention backend explicitly.
- Use an image newer than the late-Sept SM120 GDN fp32-state fix, or set `--linear-attn-prefill-backend triton`.
- Avoid Qwen3.6-era FP8 builds (0.5.10.post1).

### Cited Findings
- **#49209 (open, opened 9 Nov 2026).** On sm_120, a CUDA 13 wheel install of SGLang 0.5.23 cannot serve out of the box:
  - deep_gemm fails because `CUDA_HOME` is unset.
  - FlashInfer and sgl-kernel JIT hit a CCCL minor-version mismatch (nvcc 13.5 versus runtime 13.0).
  - Linking fails on `lib64/libcudart` (PR #49880 pending).
  - Smoke-test workarounds: `NVCC_APPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`, or launch with `--attention-backend triton --sampling-backend pytorch`.
  - Docker images are not mentioned in the thread.

  — [sglang #49209](https://github.com/sgl-project/sglang/issues/49209)
- **#36532 (closed 25 Sep 2026).** On SM120, `--linear-attn-prefill-backend flashinfer` together with `--linear-attn-decode-backend flashinfer` crashes during warmup. Prefill needs fp32 `state_checkpoints`, but decode on SM100+ requires `--mamba-ssm-dtype bfloat16`.
  - Working combination: prefill `triton`, decode `flashinfer`, `--mamba-ssm-dtype bfloat16`.
  - Fixed on main by PR #34859, which casts to fp32 on SM120 and writes back in the pool dtype.

  — [sglang #36532](https://github.com/sgl-project/sglang/issues/36532)
- **#14814 (late 2025, older).** On the RTX 5090, attention auto-selection picked `trtllm_mha` and raised a ValueError during SM detection. Always pass `--attention-backend`. — [sglang #14814](https://github.com/sgl-project/sglang/issues/14814)
- **#23687 (version-specific, 0.5.10.post1 / `v0.5.10.post1-cu130`).** Qwen3.6-27B-FP8 dense silently dropped `weight_scale_inv` (the gate_up loop bug in `qwen3_5.py`), producing garbage output on RTX 5090. — [sglang #23687](https://github.com/sgl-project/sglang/issues/23687)
- **#23150 (0.5.10.post1).** Qwen3.6-35B-A3B-FP8 with CPU offload crashes on the first generation. — [sglang #23150](https://github.com/sgl-project/sglang/issues/23150)
- **v0.5.22** fixed hybrid linear models resuming from wrong mamba states under speculative decoding plus structured output (#43029). — [SGLang releases](https://github.com/sgl-project/sglang/releases)
- **Community 5090 notes:**
  - Requires driver ≥580.
  - Mid-decode OOM can occur when the client's context cap exceeds the real pool, so set the client limit to the measured pool.
  - `extra_buffer_lazy` is incompatible with PD-disaggregation.
  - One report saw prefill TTFT slow ~2.3× after hours of mixed load, and a restart fixed it.

  — [darksidewalker repo (community)](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)
- **Cookbook coverage.** The broader SM12x sweep (202 cells) checked GSM8K accuracy only (93.18–95.15%). Throughput "was not re-taken". — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)

### Inferences
- The August `dev-qwen38-27b-dflash2` and `nightly-dev-cu13-20260830` images predate the #36532 fix. With them, do not set both GDN phases to flashinfer.
- With v0.5.23 the all-FlashInfer GDN combination should work, but it is not independently confirmed on the 5090, so A/B it against triton prefill.

### Gaps
- No public issue specific to Qwen3.8-27B on the RTX 5090 in v0.5.21–v0.5.23 was found. That means either none exists or nothing has been reported.
- No source confirms whether PR #34859 landed in v0.5.20 (cut 18 Sep) or only in v0.5.21+.
