# FP8 KV cache for Inkling-2-Mini (SGLang, RTX 5090 / sm120)

Date: 2026-11-24. Scope: desk research plus a grep-only read of the SGLang source in
`lmsysorg/sglang:inkling-2-mini` (sglang 0.0.0.dev1+g03fde9cc3.d20261120). No server
was started and no GPU was used, so every runtime claim below comes from reading source.

## Verdict
**Avoid on this setup. It is a blocker, not a quality tradeoff.** In this image, Inkling2
attention runs only on FA4. The SM120 FA4 path has no FP8 or MXFP8 kernels, so none of
`fp8_e4m3`, `fp8_e5m2` or `mxfp8` should run on the RTX 5090. Keep `--kv-cache-dtype auto`
(BF16). On a GPU that does support it (B200/B300/GB300), the vendor-recommended KV option
for Inkling is `mxfp8`, not per-tensor FP8.

## 1. Source evidence (image, paths under /sgl-workspace/sglang/python/sglang)
- `srt/models/inkling_common/inkling2_attn.py::_forward` asserts
  `serving_attention_backend(...) == "fa4"` ("Inkling2 requires FA4 attention").
  `arg_groups/model_overrides/inkling.py` also pins fa4 for Inkling2 on sm120. So the
  flashinfer and triton backends are not options for this model.
- `kernels/ops/attention/flash_attn/cute/interface.py`:
  - `fp8_kv_dequant` (bf16 Q reading an fp8 KV cache, cast in-kernel) is enabled only when
    `arch // 10 == 9` (Hopper).
  - `is_fp8 = v.dtype in (e4m3, e5m2) and not fp8_kv_dequant`, followed by
    `assert arch // 10 == 10, "FP8 is only supported on SM100 ... for FA4 CuTe."`
  - The MXFP8 path (`qk_blockscaled` / `v_blockscaled`) stores V as fp8, so it also sets
    `is_fp8` and hits the same SM100-only assert.
- `kernels/ops/attention/fa4_sm120/` (the sm120 forward host: `runtime.py`, `flash_fwd.py`,
  `flash_fwd_decode.py`) contains no FP8 or MXFP8 code. Its cached fast paths are
  registered only when every descale and scale-factor argument is None.
- `srt/layers/attention/flashattention_backend.py::prepare_paged_mha_query`: for plain fp8,
  decode casts Q to the KV dtype (`q.to(kv_cache_dtype)`) and FA4 prefill does not. The
  result is either the SM100 assert (decode) or a Q/K dtype mismatch (prefill). Expect a
  crash on the first forward, or at CUDA-graph capture.
- `srt/mem_cache/kv_cache_dtype.py`: when the target uses fp8 KV, a DFLASH fa4 draft is
  forced back to BF16 KV ("fa4 needs K.dtype == Q.dtype"). This shows the fa4 path does
  not read fp8 KV in general. `--speculative-draft-kv-cache-dtype` exists as a separate
  knob for the draft.
- The checkpoint has no KV scales: 0 `k_scale`/`v_scale` tensors in
  `model.safetensors.index.json`, and `hf_quant_config.json` sets no `kv_cache_quant_algo`.
  Per-tensor FP8 would therefore run at the default scale of 1.0 (uncalibrated).

## 2. Model and family specifics
- Model card (`/alex/gemma_swe_artifacts/models/Inkling-2-Mini/README.md`): it says nothing
  about KV dtype. Weights are mixed NVFP4 and MXFP8. Architecture: 24 layers, middle 12
  looped three times (48 applications). 20 of 24 layers are local (SWA 1024) and 4 are
  global. It has a short-conv (`sconv`) state, which SGLang keeps in its mamba pool. There
  are no real mamba layers.
- Config features that would help FP8: `qk_l2_clip_threshold` 22.6, value norm without
  gamma, and attention-sink and relative-bias terms. K and V norms are bounded, so the
  e4m3 range (max 448) at scale 1.0 is less risky than for a typical model. This is an
  inference only, not measured.
- SGLang cookbook, Inkling and Inkling-Small (in-image `docs/cookbook/.../ThinkingMachines/`):
  it offers a "Long Context (MXFP8 KV)" tier, `--kv-cache-dtype mxfp8`. It is "Blackwell
  only (B200/B300/GB200/GB300)" and verified end to end on B200, B300 and GB300. The
  stated cost is a "~5% decode latency penalty" and "some accuracy loss at long context
  lengths"; the cookbook says to "treat it as a capacity lever, not a speed one". It
  publishes no numbers. Per-tensor `fp8_e4m3` is never recommended for Inkling.
- SGLang cookbook, Inkling-2-Mini (https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini):
  - No KV-dtype option.
  - RTX 5090: TP1/EP1 on FA4, context capped at 32768 with DSpark (65536 for Balanced),
    and `--max-running-requests 4` with DSpark.
  - The 5090, RTX PRO 6000 and DGX Spark recipes scored 93.6–94.2% on gsm8k (1319 questions).
  - Capacity alternative: `--inkling2-loop-share-cache` "about doubles the KV pool" and
    scored 90.0% against 88.5% at the default 3 passes (hardware not stated). It applies
    to variable-loop checkpoints; our config has `is_varloop: false`, so it probably does
    not apply here.

## 3. General evidence on FP8 KV quality (other models)
vLLM, "The State of FP8 KV-Cache and Attention Quantization" (2026-04-22), https://vllm.ai/blog/2026-04-22-fp8-kvcache.
All runs used **uncalibrated per-tensor scales (1.0)**, with FP8 for both QK and PV.
| Setup | Result vs BF16 |
| --- | --- |
| Hopper FA3, NIAH 128k | 91% → 13% before the accumulation fix, 89% after |
| Qwen3-30B-A3B-Thinking reasoning suite (incl. GPQA-D, AIME, LiveCodeBench v6) | at most 1–2 points lower; worst case 97% recovery |
| Qwen3.5-27B reasoning | at most 0.7 points lower; worst case 99% (AIME25) |
| MRCR long context | 93–98% AUC recovery (Llama-3.3-70B, Qwen3-30B) |
| Qwen3-30B on B200 / FlashInfer | about 1 point lower; MRCR 93–96% |

Other guidance from the post:
- Keep BF16 below about 7k context.
- Skip sliding-window layers on hybrid models (`--kv-cache-dtype-skip-layers sliding_window`
  for gpt-oss).
- Calibrate with llm-compressor if your own workload shifts down persistently.

Throughput from the same post:
- Under load, gpt-oss-20b (an SWA hybrid like ours) gains only +4.8% output throughput;
  Llama-8B gains +14.9%.

Other sources:
- vLLM docs (https://docs.vllm.ai/en/v0.6.6/quantization/fp8_e4m3_kvcache.html): e4m3 has
  more precision than e5m2 and needs scaling factors. Calibrated scales are recommended
  over the default.
- HF discussion (https://huggingface.co/PhalaCloud/GLM-5.2-W4AFP8/discussions/3): with
  fp8_e4m3 KV and no scales loaded (default 1.0), SGLang produced corrupted output where
  BF16 was correct. This is one anecdote, but it shows the failure mode of uncalibrated
  scales.
- No public coding or agentic benchmark (SWE-bench, Terminal-Bench) of FP8 KV was found.
  Treat the reasoning and MRCR numbers as the closest proxy.

**Expected delta if it ran (on supported hardware):**
- e4m3 at scale 1.0: about 0–2 points on reasoning and 2–7% on long-context retrieval,
  with heavy-tailed risk in multi-turn agentic use, where small errors compound over 10–30k
  tokens.
- e5m2: worse precision (2 mantissa bits), so do not use it.
- Calibrated scales or block-scaled MXFP8: safer than scale 1.0.

## 4. Speculative decoding and throughput
- No public measurement of FP8 KV against DSpark/EAGLE accept rate was found.
- Mechanism: the draft head reads target hidden states and its own KV. Target-side KV
  noise shifts the target distribution slightly, so expect at most a small change in
  accept length (likely within ±2–3%; inference, not measured). The MXFP8 cookbook's ~5%
  decode-latency penalty would add to that.
- On this setup, 20/24 layers are SWA 1024 (`swa_full_tokens_ratio` 0.1), so most KV
  memory is already small. FP8 would mainly shrink the 4 global layers. At 32k context and
  max 4 requests the memory gain is modest, and the vLLM SWA-hybrid data (+4.8%) suggests
  little throughput upside.
- Unmeasured in this repo: whether the 5090 is actually KV-pool-bound at
  `--max-running-requests 4`. Check `#tokens` and KV usage in the SGLang logs before
  pursuing this further.

## Recommendation
- RTX 5090: `--kv-cache-dtype auto` (BF16). Do not pass fp8_e4m3, fp8_e5m2 or mxfp8.
- If capacity is ever the limit on B200-class hardware:
  1. Use `--kv-cache-dtype mxfp8` (block-scaled, no calibration needed).
  2. A/B it against BF16 on our task set (resolve rate) and on `avg_spec_accept_length`.
  3. Do not use per-tensor fp8 with scale 1.0.
- To verify the blocker empirically, one bounded launch with `--kv-cache-dtype fp8_e4m3`
  on an admitted GPU (via gpu_queue) should fail at the first forward or at CUDA-graph
  capture. Not done here: the brief forbade it.
