# Serving harness-hub/Qwen3.8-27B-pi-adapted on 1x RTX 5090, and the Inkling-2-Mini SGLang reference

Research date: 2026-11-27. Web research only; nothing was run locally. Version numbers are given where the sources state them.

## Q1. What does the adapter cover, what do its cards say, and which merged or quantized versions exist?

### Takeaway
The adapter (PEFT 0.21.2, r=32, alpha=64) targets q/k/v/o/gate/up/down only. In the hybrid Qwen3.8 layout, that means attention LoRA on the 16 full-attention layers and MLP LoRA on all 64 layers, for 256 LoRA'd linears. The Gated DeltaNet projections are not adapted. No official merged BF16, FP8, NVFP4 or AWQ build exists. The only official merged quant is a llama.cpp Q8_0 GGUF (28.6 GB). Neither card gives tok/s figures.

### Cited Findings
- adapter_config.json: `peft_type: LORA`, `peft_version: 0.21.2`, `r: 32`, `lora_alpha: 64`, `lora_dropout: 0.0`, `use_dora/use_rslora: false`, `modules_to_save: null`, `target_modules: [k_proj, o_proj, gate_proj, v_proj, up_proj, down_proj, q_proj]`, `base_model_name_or_path: Qwen/Qwen3.8-27B` — [adapter_config.json](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted/raw/main/adapter_config.json)
- Base config: `Qwen3_5ForConditionalGeneration` (model_type `qwen3_5`), 64 layers, `full_attention_interval: 4` (48 linear_attention plus 16 full_attention layers), hidden 5120, intermediate 17408, vocab 248320, `mtp_num_hidden_layers: 1`, `mamba_ssm_dtype: float32`, bf16 — [Qwen3.8-27B config.json](https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/config.json)
- A third-party merge describes the adapter as "rank 32, alpha 64, 256 linear layers". That fits 16 full-attention layers x 4 attention projections plus 64 layers x 3 MLP projections = 256, so no DeltaNet projection is adapted. The same merge was done in float32 and stored as BF16, and keeps the MTP head unchanged from the base — [grokked-it/Qwen3.8-27B-pi-oQ6e-fp16-mtp](https://huggingface.co/grokked-it/Qwen3.8-27B-pi-oQ6e-fp16-mtp)
- Adapter card: trained with TRL AsyncGRPO (experimental), lr 2e-5, checkpoint at step 160. It gives a vLLM serving recipe: `--enable-lora --max-lora-rank 32 --lora-modules ... --language-model-only --enable-prefix-caching --mamba-cache-mode align --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --max-model-len 131072`, with thinking disabled through `--default-chat-template-kwargs`. It notes that prefix caching on this hybrid needs `--mamba-cache-mode align`. SGLang is not mentioned, and no tok/s is given. Merging is described as a local PEFT merge to a roughly 54 GB BF16 checkpoint. No hosted merged model exists. The Responses API was not trained or evaluated; use `"api": "openai-completions"` — [adapter card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted)
- Reported quality (BF16 adapter on vLLM, pi harness, temperature 0.8, 100 steps): SWE-bench Pro hard-51 39.2% -> 64.7%; Terminal-Bench 2.1 39.5% -> 55.8%; thinking off, with about 4.5x fewer tokens than the base at max thinking — [GGUF card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF)
- GGUF repo files: `Qwen3.8-27B-pi-Q8_0.gguf` (28.6 GB; adapter merged into the BF16 base, then quantized) and `Qwen3.8-27B-pi-lora-F16.gguf` (319 MB; adapter only, converted with `convert_lora_to_gguf.py --outtype f16`). Commands: `llama serve -hf harness-hub/Qwen3.8-27B-pi-adapted-GGUF:Q8_0 --chat-template-kwargs '{"enable_thinking": false}' -c 65536 --alias qwen3.8-pi`, or `-m Qwen3.8-27B-Q8_0.gguf --lora Qwen3.8-27B-pi-lora-F16.gguf` on top of `ggml-org/Qwen3.8-27B-GGUF`. The card advises that a base closer to BF16 gives behavior closer to training, with Q8_0 as the default. The GGUFs were not re-evaluated. No tok/s or MTP notes — [GGUF card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF)
- The HF model tree lists 18 derived quants: MLX at 2.5, 3, 4, 6, 8 bit and BF16 (netprojects, mlx-community OptiQ-4bit); GGUFs (netprojects, prithivMLmods, IsValorum BF16-GGUF and APEX variants); `PichlerD/Qwen3.8-27B-pi-INT8-QEngine`; and oMLX builds with MTP (`grokked-it/...-oQ6e-fp16-mtp`, `dawidvdh/...-oQ4e-mtp`). None are FP8, NVFP4, AWQ or GPTQ — [HF quantizations list](https://huggingface.co/models?other=base_model:quantized:harness-hub/Qwen3.8-27B-pi-adapted)
- The grokked-it oQ6e merge reported 93% MTP draft acceptance with the unchanged base MTP head. The author calls this a two-request smoke test, not a measurement — [grokked-it card](https://huggingface.co/grokked-it/Qwen3.8-27B-pi-oQ6e-fp16-mtp)
- An NVFP4 build of the base exists (`unsloth/Qwen3.8-27B-NVFP4`). A discussion there reports SGLang cannot load an FP8 `lm_head`, so some quantized checkpoints fail in SGLang but load in vLLM — [unsloth NVFP4 discussion #14](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/discussions/14)

### Inferences
- A BF16 base (about 54 GB) cannot fit on a 32 GB 5090. "Dynamic LoRA on the trained BF16 base" is therefore not an option on this card. Any single-5090 deployment puts the adapter on a quantized base or quantizes a merged model.
- Since DeltaNet in_proj/out_proj are untouched, the adapter does not depend on LoRA support inside the GDN layers. Engine bugs in LoRA over GDN layers would matter only if they also break the dense MLP and full-attention paths (see the vLLM issues in Q2).
- The merged Q8_0 GGUF (28.6 GB) leaves only about 3 GB for KV, GDN state and the CUDA context on a 32 GB card, so its 64k context is tight.

### Gaps
- No tok/s numbers for this adapter on any GPU in either card.
- I found no hosted merged-then-FP8/NVFP4/AWQ safetensors build of the pi adapter usable by SGLang.

## Q2. SGLang LoRA support: hybrid Qwen3.5/3.8, quantized bases, speculative decoding, CUDA graphs, backends and overhead

### Takeaway
SGLang LoRA is documented with `--lora-backend triton|csgmv`. Since PR #34337 (merged to main 2026-08-21), LoRA works with NEXTN (MTP), EAGLE, DFLASH and DSPARK speculative decoding and CUDA graphs. That PR was tested on the hybrid Qwen3.5-35B-A3B with NEXTN. The draft stays unadapted, so acceptance can fall. LoRA on FP8/NVFP4 bases is not systematically validated: it is a 2026-H2 roadmap item, with several FP8-specific bug fixes so far. LoRA overhead is large in single-stream decode, about 30% from the LoRA kernels in one measurement.

### Cited Findings
- Flags: `--enable-lora` (set automatically by `--lora-paths`), `--lora-paths` (`PATH`, `NAME=PATH`, or JSON with `lora_name/lora_path/pinned`), `--max-loras-per-batch` (default 8, one slot for base), `--max-loaded-loras`, `--lora-eviction-policy lru|fifo`, `--lora-backend triton|csgmv`, `--max-lora-rank`, `--lora-target-modules` (or `all`), `--max-lora-chunk-size` (csgmv only, default 16), `--enable-lora-overlap-loading`, `--lora-drain-wait-threshold`. The docs claim csgmv gives 20-80% lower latency than triton for high-concurrency workloads. Cutlass/CUDA backends are "planned". DP-attention requires `triton` and all adapters pinned; decode CUDA graphs are supported and LoRA prefill runs eagerly. The docs advise targeting only the modules you need, because each extra module adds cost. The doc is inconsistent about whether csgmv is the default — [SGLang LoRA docs](https://docs.sglang.io/advanced_features/lora.html)
- PR #28395 (single-adapter LoRA plus NEXTN/EAGLE) was closed unmerged on 2026-09-17. Its measurements on an MoE plus NEXTN model, single-stream decode: base with `flashinfer_trtllm` MoE runner about 200-250 tok/s; base with `triton` about 87; LoRA with `triton` about 60. LoRA forced the triton MoE runner (about 2.5x slower), and the LoRA kernels added about 30% on top. The draft worker has LoRA stripped (`make_draft_server_args()`); NEXTN accept length stayed about 3.0 up to 46K context — [PR #28395](https://github.com/sgl-project/sglang/pull/28395)
- PR #34337 "Support multi-adapter LoRA with EAGLE/NEXTN/DFLASH/DSPARK speculative decoding" was merged 2026-08-21 (release tag not stated). The shared draft runs unadapted, so output stays lossless but the accept rate can drop. Mixed base and LoRA batching works. CUDA graphs are supported, with the Triton graph path asserting that verify width equals the captured segment width. The PR rejects `--speculative-adaptive`, the `experimental_sgl_trtllm` MoE runner and `SGLANG_ENABLE_OVERLAP_PLAN_STREAM`, and flags `--enable-two-batch-overlap` and `--enable-lora-overlap-loading` as broken. Tested on Qwen3.5-35B-A3B + NEXTN, Llama-3.1-8B + DFLASH, Inkling-Small + DSPARK and Qwen3-30B-A3B + EAGLE3. Accept length base vs adapters: NEXTN 3.097 vs 3.208; DFLASH 2.793 vs 2.708/2.669; DSPARK 2.919 vs 2.878/2.663. "Heavier-shifting" private adapters on Qwen3.5-35B-A3B lost 19-43% accept length. Qwen3.5-35B-A3B, TP4: at concurrency 1, LoRA with spec 327.3 tok/s vs LoRA without spec 154.4; at concurrency 32, LoRA with spec 1419.7 vs base without spec 5788.8 — [PR #34337](https://github.com/sgl-project/sglang/pull/34337)
- Hybrid Qwen3-Next support (GDN backend, linear-state memory pool, MTP with `MambaStateUpdateCudaGraphRunner` for verify) arrived in PR #10233. Qwen3.5/Next optimization tracking is in #18590 — [PR #10233](https://github.com/sgl-project/sglang/pull/10233); [Issue #18590](https://github.com/sgl-project/sglang/issues/18590)
- Issue #21876 (SGLang v0.5.9): `--enable-lora` on Qwen3.5 MoE multimodal crashes in LoRAManager with `'Qwen3_5MoeConfig' has no attribute 'num_hidden_layers'`, because the value sits in the text sub-config. The dense `Qwen3_5ForConditionalGeneration` may share the same composite-config pattern. I found no fix status — [Issue #21876](https://github.com/sgl-project/sglang/issues/21876)
- Quantized bases: issue #9449 requested LoRA for FP8/INT8 bases and is closed. PR #31066 fixed FP8 base plus LoRA crashing at TP>1 because LoRA-B buffers were sized unsharded; BF16 worked. PR #22323 fixed quantized-MoE LoRA running Triton kernels with unquantized descriptors (wrong outputs or crashes). The 2026-H2 quantization roadmap lists "LoRA validation for dense and MoE FP8/NVFP4/MXFP4/W4A8" as planned. For diffusion, dynamic LoRA on FP8 works because the delta is added to the layer output, while static merge into FP8 crashes (#35970/#35975) — [Issue #9449](https://github.com/sgl-project/sglang/issues/9449); [PR #31066](https://github.com/sgl-project/sglang/pull/31066); [PR #22323](https://github.com/sgl-project/sglang/pull/22323); [Roadmap #31783](https://github.com/sgl-project/sglang/issues/31783); [Issue #35970](https://github.com/sgl-project/sglang/issues/35970)
- vLLM comparison: on hybrid-GDN Qwen3.5/3.6, `enable_lora` reportedly does not change generations vs base while HF PEFT does (#49354). LoRA targeting q/k/v on Qwen-3.5-27B failed to run because of GQA (#36372) — [vLLM #49354](https://github.com/vllm-project/vllm/issues/49354); [vLLM #36372](https://github.com/vllm-project/vllm/issues/36372)

### Inferences
- On a single 5090, dynamic LoRA in SGLang would run on an FP8 base (about 27-28 GB of weights, which leaves too little KV room) or an NVFP4 base (unvalidated for LoRA). It would also add about 30% decode overhead and lose some MTP acceptance. The only upside of the dynamic route is fidelity: the LoRA delta stays in high precision instead of being rounded into quantized weights.
- For a single adapter at concurrency 1-4, csgmv vs triton matters less than avoiding LoRA entirely. Overhead scales with the 256 LoRA'd linears per token.
- Silent no-op LoRA on GDN models has been reported in vLLM (#49354). Any dynamic-LoRA deployment should first check that greedy outputs differ from the base and match PEFT.

### Gaps
- No SGLang LoRA test on dense Qwen3.8-27B or Qwen3.5-27B was found. Neither was LoRA on an NVFP4 base in SGLang, or LoRA on SM120 (5090).
- Which SGLang release tag first contains #34337 is not stated.

## Q3. Merge-then-quantize pipeline, quality risks and MTP validity

### Takeaway
Merge in fp32 (not bf16), then quantize the merged model, and exclude the MTP head from quantization. The base MTP head stays structurally valid, because the LoRA never touched it. Its acceptance is not guaranteed: anecdotal reports range from no change to 19-43% lower accept length under heavier-shifting adapters. The main quality risk is that a small LoRA delta (relative norm about 1e-3) partly vanishes when rounded into bf16 or 4-bit weights.

### Cited Findings
- For a Qwen3.8-27B LoRA, ‖Δ‖/‖W‖ was about 4e-4 to 1e-3. Delta "survival" after merge was 31-61% in bf16 and 94-99.9% in fp16, and NVFP4 attenuates it further. Recommendation: merge in fp32 and store fp16. Held-out pass rate was 70% with runtime LoRA vs 60-62% after fp32 -> fp16 -> NVFP4 merge. Throughput on 2x RTX 5060 Ti, vLLM 0.28, FP8 KV, 3 MTP tokens, ModelOpt 0.45: NVFP4 base with no adapter and MTP 54.1 tok/s; plus runtime LoRA with MTP 48.9; runtime LoRA without MTP 27.4; merged NVFP4 with MTP 54.5. MTP acceptance was 0.43 with and without the adapter. The author recommends runtime LoRA over merge for quality. These are single-author, unverified figures — [Shockem/Qwen3.8-27b-Terse-Coder-LoRA](https://huggingface.co/Shockem/Qwen3.8-27b-Terse-Coder-LoRA)
- The grokked-it merge was computed in float32, stored BF16 shard by shard, and kept the base MTP head unchanged, with about 93% acceptance on a two-request smoke test. The author notes the head "was trained against the original backbone, not the adapted one" — [grokked-it card](https://huggingface.co/grokked-it/Qwen3.8-27B-pi-oQ6e-fp16-mtp)
- An unadapted draft means a lossless but possibly lower accept rate. On Qwen3.5-35B-A3B, NEXTN accept length did not drop for test adapters (3.097 -> 3.208), but fell 19-43% for heavier-shifting adapters — [PR #34337](https://github.com/sgl-project/sglang/pull/34337)
- 0% MTP acceptance after quantization is usually a packaging bug: missing `mtp.*` tensors, or a BF16 head loaded into FP8 parameters without scales. One example is vLLM #36331 on Qwen3.5-122B NVFP4. A fix (PR #258 in a vLLM fork) made a whole-head `mtp` quantization exclusion be honored — [vLLM #36331](https://github.com/vllm-project/vllm/issues/36331); [PR #258](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/258)
- On Qwen3.5-9B, an NVFP4-quantized MTP head showed no measurable acceptance degradation in replay tests (single research harness) — [hqmtp](https://github.com/avifenesh/hqmtp)
- The official harness-hub Q8_0 GGUF was made by merging into the BF16 base, then quantizing, and was not re-evaluated — [GGUF card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF)

### Inferences
- Suggested pipeline, assembled from the sources above and not tested end to end:
  1. Load the BF16 base in fp32, then run PEFT `merge_and_unload()` (or a manual W + (alpha/r)·B·A with alpha/r = 2).
  2. Quantize directly from the fp32/fp16 merged weights with ModelOpt NVFP4, or llm-compressor FP8 dynamic for a near-lossless 27-28 GB build. Avoid a lossy bf16 intermediate.
  3. Exclude `mtp.*`, `lm_head`, embeddings, vision, and probably the GDN `in_proj_a/b`/conv/state parameters.
  4. Copy the base `mtp.*` tensors unchanged.
  5. Verify that the checkpoint has the `mtp` keys and that the MTP accept length is above zero.
- Quality risk is lower here than for the Terse-Coder adapter: the pi adapter is r=32 with alpha/r=2 and was RL-trained to 160 steps. Its delta size is unmeasured, though, so measure delta survival (‖Q(W+Δ) − Q(W)‖ vs ‖Δ‖) before trusting a 4-bit merge.
- On a 5090, NVFP4 merged weights (about 15-17 GB) plus MTP is the likely speed maximum. FP8 merged (about 27-28 GB) fits poorly. Q8_0 GGUF in llama.cpp is the officially sanctioned fidelity path.

### Gaps
- No controlled A/B of the base MTP head on the merged pi adapter (accept length vs base) was found.
- No published ModelOpt/llm-compressor recipe specific to Qwen3.8-27B with an MTP exclusion list was found in this pass.
- No SGLang tok/s for Qwen3.8-27B NVFP4 + NEXTN on a 5090 was found here (other notes may cover it).

## Q4. Inkling-2-Mini SGLang reference on Blackwell

### Takeaway
The image is `lmsysorg/sglang:inkling-2-mini`, a dedicated tag: Inkling support was not in a regular release at the time of these reports. Speculation uses the bundled 3-layer DSpark draft via `--speculative-algorithm DSPARK --speculative-num-draft-tokens 8`. Reported single-stream decode: about 285 tok/s for SGLang on one RTX 5090 (one tester), about 180 tok/s for the SGLang template on RTX PRO 6000 (Runpod), and 169 tok/s for vLLM on a 5090.

### Cited Findings
- Model: about 26B total / 3B active MoE (128 experts, top-8), 24 physical layers with layers 6-17 looped 3x (48 logical visits), hidden 2304, sliding-window (1024) to full-attention ratio of 5:1, 1M context. Expert weights are mixed NVFP4/MXFP8. Published 2026-11-20. Base launch: `python -m sglang.launch_server --attention-backend fa4 --dtype bfloat16 --tp 1 --page-size 128 --grammar-backend xgrammar` (plus a torch BF16 GEMM backend and `--enable-multimodal`). DSpark is a 3-layer draft reading decoder visits 5, 23 and 41 plus the final state; enable it with `--speculative-algorithm DSPARK --context-length 131072`. The blog benchmarks on B300 only, and its numbers are in a chart image — [HF blog](https://huggingface.co/blog/inkling2mini)
- Full single-GPU Blackwell (RTX PRO 6000, SM120) command:
  ```
  docker run -d --gpus '"device=0"' --ipc=host --shm-size=16g -p 127.0.0.1:30000:30000 \
    -e SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1 -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 \
    lmsysorg/sglang:inkling-2-mini python3 -m sglang.launch_server --model-path <model> \
    --tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 --page-size 128 --kv-cache-dtype auto \
    --context-length 262144 --max-running-requests 16 --mem-fraction-static 0.88 --enable-multimodal \
    --grammar-backend xgrammar --reasoning-parser inkling --tool-call-parser inkling2 \
    --speculative-algorithm DSPARK --speculative-num-draft-tokens 8 \
    --speculative-dspark-lm-head-dtype mxfp8 --host 0.0.0.0 --port 30000
  ```
  The card gives no tok/s or acceptance figures — [Infatoshi/Inkling-2-Mini-heretic](https://huggingface.co/Infatoshi/Inkling-2-Mini-heretic)
- DGX Spark repos pin the image by digest, note that Inkling SGLang support is not yet in a release, and use the cookbook value `SPECULATIVE_NUM_DRAFT_TOKENS=8`. One reports speedbench c1 rising from 40.6 to 55.8 tok/s with its overlays — [cqingwang/Inkling-2-Mini](https://github.com/cqingwang/Inkling-2-Mini); [sybil PR #519](https://github.com/sybil-solutions/local-ai-registry/pull/519); [search summary of these repos](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark)
- RTX 5090 (one tester, 2026-11-25): SGLang with original dense weights, BF16 KV, a model-specific DFlash2 patch and a 139,264-token KV pool across 2 slots gave a short agent chat at 285 tok/s estimated decode (median of 3), vs 388 for the Basalt 0.5.7 engine with DSpark and FP8 KV. With two concurrent requests, combined throughput was 469 (SGLang) vs 494 (Basalt). Basalt headline: 370 conversation, 321 prose, 706 structured JSON tok/s, and about 283 tok/s single-stream at 60k context. DSpark caps of 4 and 6 gave no gain over 8, and DFlash2 width 8 was best on prose and code. Most tests used the uncensored checkpoint, and no SGLang version or flags were published — [wjurkowlaniec/inkling-2-mini-rtx5090](https://github.com/wjurkowlaniec/inkling-2-mini-rtx5090)
- Runpod medians at concurrency 1: RTX PRO 6000 SGLang (native weights, speculative decoding on, method unnamed) 180 tok/s (268 on code; rerun 177.6); RTX PRO 6000 vLLM 149.5; RTX 5090 vLLM 169.3; RTX 4090 llama.cpp IQ4_NL 69.5. The checkpoint is about 20 GB, and the llama.cpp IQ4_NL GGUF is 17.6 GB — [Runpod blog](https://www.runpod.io/blog/inkling-2-mini-on-runpod)
- The vLLM equivalent uses `--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'`. Do not mix it with the SGLang flags — [search summary citing freakyjolly guide](https://freakyjolly.com/inkling-2-mini-local-guide/)
- LocalMaxxing lists a top single-5090 run of 526.2 tok/s (custom engine, not SGLang), an SGLang 5090 entry of 440.5 tok/s that is a two-GPU setup, and a median across runs of 120.4 — [LocalMaxxing](https://www.localmaxxing.com/en/models/thinkingmachines/Inkling-2-Mini)
- Thinking Machines publishes no official tok/s figures — [compute-market guide](https://www.compute-market.com/blog/inkling-2-mini-local-hardware-guide-2026)

### Inferences
- Reference config for a 5090: the command above with `--context-length 131072` (per the HF blog) and `--mem-fraction-static` around 0.85-0.88. The checkpoint is about 20 GB, leaving about 9-10 GB for KV and the draft. Expected single-stream decode is about 250-300 tok/s from the one measured SGLang run (285).
- The two reference stacks differ: Inkling is a 3B-active MoE with native NVFP4/MXFP8 experts, while Qwen3.8-27B is a 27B dense hybrid. Inkling's tok/s is therefore an upper reference, not a target for the Qwen adapter. A 27B dense model is bandwidth-bound at roughly 9x the active bytes.

### Gaps
- I could not verify the "Unsloth reports 125 tok/s llama.cpp on RTX PRO 6000" figure. The HF blog does not mention it, and I did not reach Unsloth's docs within the tool budget.
- No DSpark acceptance length on a 5090 was published by any source found.
- An SGLang release or version number for the `inkling-2-mini` tag was not stated anywhere; sources only pin by digest.
- The Strata "4,087 tok/s on RTX 5090" claim is a promotional social post. It is unverified and probably an aggregate or prefill metric — [X trending](https://x.com/i/trending/2124478189812531252)
