# Merge, quantize to NVFP4, then draft with DFlash2

The fastest single-RTX 5090 route for Qwen3.8-27B with the `harness-hub/Qwen3.8-27B-pi-adapted` LoRA has four steps. First, **merge the adapter in fp32**. Second, **quantize the merged model to NVFP4 W4A4 with an FP4 lm_head**. Third, serve it on **`lmsysorg/sglang:v0.5.23`**, or on the cookbook's `dev-cu13-qwen38-27b-dflash2` tag, with `--attention-backend flashinfer`, `--kv-cache-dtype fp8_e4m3` and `--mamba-ssm-dtype bfloat16`. Fourth, add **DFlash2 speculative decoding** with 8 draft tokens and `--max-running-requests 1`. The official SGLang cookbook reports **~203 tok/s (4.92 ms median TPOT, accept length 4.29)** for this stack on the base model, which it calls the best result on this card. Matched community harnesses land at **140–220 tok/s**. Plan for **~140–180 tok/s sustained** on agentic work, and expect less after the merge, because the drafter was trained against the base model, not the adapted one. There are two reasons not to serve the LoRA dynamically on this card. The BF16 base (~54 GB) cannot fit in 32 GB. And SGLang LoRA on NVFP4 bases is still an unvalidated roadmap item that costs about 30% of decode speed. **FlashAttention 4 is not usable here**: SGLang supports FA4 for hybrid GDN models only on SM100. The reference point, Inkling-2-Mini, is a 3B-active MoE. On its dedicated `lmsysorg/sglang:inkling-2-mini` image with DSpark speculation, one tester measured **~285 tok/s** on a 5090, about 1.4–2× what the dense 27B Qwen reaches. Nothing in this report was run locally. Every command is assembled from sources.

## Only NVFP4 leaves room for context and a drafter in 32 GB

The weight budget decides the setup. Official FP8 weights are ~28.5 GB, which the cookbook calls "not serviceable beyond bs≤2 on 32GB cards", and it recommends NVFP4 at ~16.5 GB instead ([SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)). Decode on the 5090 is bandwidth-bound, reaching ~87% of the 1.79 TB/s peak ([jared-hpc](https://jared-hpc.com/posts/nvfp4-qwen38-27b-rtx5090/)), so every byte removed speeds it up. A fully NVFP4 build with an FP4 lm_head (17.92 GB) decoded at **86.8 tok/s**, against **69.5** for NVIDIA's build, which keeps attention and GDN in FP8. Quality on a matched 328-item eval was statistically tied (79.0% vs 78.7%) ([jared-hpc](https://jared-hpc.com/posts/nvfp4-qwen38-27b-rtx5090/); [gittensor card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090)). NVIDIA's own NVFP4 card puts its losses against BF16 at about one point on most benchmarks ([nvidia/Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)). One counter-example exists: a custom NVFP4 build passed smoke tests but looped on a 79K-token trajectory because of a wrong RMSNorm fold ([Yanshuo Chen](https://chenyanshuo.com/blog/qwen38-5090.html)). Long-trajectory testing of any home-made quant is therefore mandatory.

The other flags follow from the SM120 cookbook rules.

**Attention.** Use `flashinfer`. `trtllm_mha` is SM100-only, and auto-selection has crashed on the 5090 before, so always pass the flag ([cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B); [#14814](https://github.com/sgl-project/sglang/issues/14814)). FA4 is listed for hybrid GDN only on SM100, with page size 128 and no FP8 KV ([attention docs](https://docs.sglang.io/docs/advanced_features/attention_backend)). The community SM120 FA4 builds bundle unmerged PRs and lack paged KV for serving ([Dao-AILab #2307](https://github.com/Dao-AILab/flash-attention/issues/2307)).

**Linear attention (GDN).** `--linear-attn-backend` defaults to `triton`. On SM120, setting both prefill and decode to `flashinfer` crashed at warmup until PR #34859. The known-good combination is Triton prefill with FlashInfer decode and bf16 state ([#36532](https://github.com/sgl-project/sglang/issues/36532)). It is an A/B candidate, not a cookbook default.

**KV cache and SSM state.** Use `fp8_e4m3` KV, which every cookbook recipe pins. bf16 SSM state gives a 97,280-token KV pool against 68,588 with fp32 ([cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)). NVFP4 KV is experimental on SM12x and cost 1.6 points on SWE-bench Verified (76.20% vs 77.80%) ([eurokommerz](https://eurokommerz.at/blog/blackwell-rtx-sm120-software-support/)), so avoid it for the eval harness.

**Chunked prefill and mamba cache.** Keep chunks at 1024–2048 tokens. An 8192-token chunk stalls GDN decode for ~600 ms at a time ([cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)), and in one test it dropped decode from 109 to 19 tok/s ([suhailmohebi](https://suhailmohebi.com/insights/rtx-5090-llm-serving/)). Use `extra_buffer_lazy` with `--max-mamba-cache-size 8`. With 4–5 slots, long multi-turn sessions hit eviction-recompute stalls of 3–14 tok/s ([darksidewalker](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)).

**Max running requests.** Always set it explicitly. With a speculative algorithm and no limit, SGLang resets it to 48 and can run out of memory at startup ([Qiita](https://qiita.com/engchina/items/d37f3169be4da2d31548)).

**Image.** The choice of `v0.5.23` over the August dev tag is an inference, not a measurement. v0.5.23 is the newest CUDA 13 release ([releases](https://github.com/sgl-project/sglang/releases)), and it postdates both the SM120 GDN-state fix and v0.5.22's fix for mamba-state resume under speculation. The cookbook's 5090 cells were verified on `dev-qwen38-27b-dflash2` ([Qiita](https://qiita.com/engchina/items/d37f3169be4da2d31548)), so benchmark both. Use the Docker images rather than wheels: a CUDA 13 wheel install of 0.5.23 on sm_120 hits JIT and CCCL mismatches ([#49209](https://github.com/sgl-project/sglang/issues/49209)).

## DFlash2 is the fastest drafter at short context

| Setup (single RTX 5090, batch 1) | tok/s | Accept length | Source and conditions |
|---|---|---|---|
| NVFP4 + DSpark (vendor) | **206.1** | – | [SGLang on X](https://x.com/sgl_project/status/2088281320422322413), config unknown |
| NVFP4 + DFlash2, bf16 state | **~203** | 4.29 | [Cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B), ISL 8K / OSL 1K, v0.5.19 |
| NVFP4 (FP4 lm_head) + DFlash2 | **221 median / 277 peak** | – | [darksidewalker](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell), Grafana, 80K context |
| gittensor NVFP4 + DSpark NVFP4 v2 | **161.7–180.3** | 2.90 | [gittensor card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090), max context 165K |
| NVFP4 + EAGLE/MTP (3/1/4), fp32 / bf16 state | **152.9 / 144.5** | – | [Cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B), hardware not named for these rows |
| NVFP4 + DFlash2, matched 32K suite | **139.7** | 2.95 | [suhailmohebi](https://suhailmohebi.com/insights/rtx-5090-llm-serving/), 29.1 GB VRAM |
| NVFP4 + DSpark v2, matched 32K suite | 110.2 | 2.05 | same |
| RadixArk NVFP4 + NEXTN (1/1/2) | 113.75 | – | [Wisely Chen](https://en.wiselychen.com/en/youtube-qwen38-27b-rtx5090-sglang-vllm-mtp-transcript/) |
| SGLang fork, NativeMTP, 128K prompt | 143.7–166.6 | 3.98 of 4 | [Yanshuo Chen](https://chenyanshuo.com/blog/qwen38-5090.html) |
| gittensor NVFP4, no speculation | 85.8 | – | [gittensor card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090) |
| vLLM NVFP4, no speculation | 57.8–86.8 | – | [Wisely Chen](https://en.wiselychen.com/en/youtube-qwen38-27b-rtx5090-sglang-vllm-mtp-transcript/); [jared-hpc](https://jared-hpc.com/posts/nvfp4-qwen38-27b-rtx5090/) |

The spread is wide: DFlash2 ranges from 140 to 220 tok/s depending on the harness. Prompt length explains most of it. Drafter acceptance falls at long context, and one long request ran at ~86 tok/s against ~260 for short ones ([darksidewalker](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)). DFlash2's ~3.6 GB BF16 drafter also limits context to about 80K. Two alternatives trade some speed for range. **DSpark NVFP4 v2** (1.41 GB) keeps 165K of context. **Native MTP** held 3.98/4 acceptance at 128K in one fork. For pi-harness trajectories that grow past 64K, MTP or DSpark v2 can beat DFlash2 in practice, even though DFlash2 wins on short-context benchmarks.

### Launch command: Qwen3.8-27B-pi (assembled from sources, not tested locally)

```bash
# /models/qwen38-pi-nvfp4 = merged pi adapter, fp32 merge -> ModelOpt NVFP4 W4A4, FP4 lm_head, mtp.* excluded (see next section)
docker run --rm --gpus '"device=<GPU-UUID>"' --ipc=host --shm-size 32g -p 30000:30000 \
  -v /models:/models -v ~/.cache/huggingface:/root/.cache/huggingface \
  lmsysorg/sglang:v0.5.23 \
  python3 -m sglang.launch_server --model-path /models/qwen38-pi-nvfp4 --trust-remote-code \
    --attention-backend flashinfer --kv-cache-dtype fp8_e4m3 \
    --mamba-ssm-dtype bfloat16 --mamba-radix-cache-strategy extra_buffer_lazy --max-mamba-cache-size 8 \
    --speculative-algorithm DFLASH --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 \
    --speculative-num-draft-tokens 8 \
    --mem-fraction-static 0.91 --chunked-prefill-size 1024 \
    --max-running-requests 1 --context-length 80000 \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder --port 30000
# A/B: --linear-attn-prefill-backend triton --linear-attn-decode-backend flashinfer
# Long context: swap the drafter for --speculative-algorithm EAGLE --speculative-num-steps 3
#   --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 (needs the mtp.* head; mem-fraction 0.92-0.93)
```

The flags combine the cookbook's DFlash2 cell with the darksidewalker 5090 preset. The cookbook's Deploy panel is generated by JavaScript, so its verbatim command was not captured. After boot, check the logged `max_running_requests` and KV pool, and set the client's context cap to the measured pool to avoid running out of memory mid-decode ([darksidewalker](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)). The adapter card trains and serves with thinking disabled ([adapter card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted)), so pass `enable_thinking: false` through the chat template kwargs.

## Merge the LoRA; do not serve it dynamically

The adapter is r=32, alpha=64, and targets only q/k/v/o and gate/up/down ([adapter_config.json](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted/raw/main/adapter_config.json)). That covers **256 linears**: attention on the 16 full-attention layers and the MLP on all 64. The Gated DeltaNet projections are untouched ([grokked-it merge](https://huggingface.co/grokked-it/Qwen3.8-27B-pi-oQ6e-fp16-mtp)). No hosted FP8, NVFP4 or AWQ merge exists. The only official merged quant is a 28.6 GB Q8_0 GGUF, which was not re-evaluated ([GGUF card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF)).

Dynamic LoRA fails on three counts. First, the BF16 base it was trained on does not fit, and an FP8 base leaves almost no room for KV. Second, SGLang lists "LoRA validation for dense and MoE FP8/NVFP4" as planned work, and its FP8+LoRA path has needed several bug fixes ([roadmap #31783](https://github.com/sgl-project/sglang/issues/31783); [PR #31066](https://github.com/sgl-project/sglang/pull/31066)). Third, LoRA kernels added about 30% to single-stream decode in one measurement ([PR #28395](https://github.com/sgl-project/sglang/pull/28395)). Speculative decoding with LoRA does work since PR #34337, merged 2026-08-21, but the draft runs unadapted, and heavily shifted adapters lost 19–43% of accept length ([PR #34337](https://github.com/sgl-project/sglang/pull/34337)). A composite-config crash (`no attribute 'num_hidden_layers'`) also hit `--enable-lora` on Qwen3.5 multimodal in v0.5.9 ([#21876](https://github.com/sgl-project/sglang/issues/21876)).

The steelman for runtime LoRA is fidelity. One Qwen3.8-27B LoRA had a delta norm only ~4e-4 to 1e-3 of the base weights. Merged in bf16, only 31–61% of that delta survived, against 94–99.9% in fp16. Its held-out pass rate fell from 70% with runtime LoRA to 60–62% after a fp32→fp16→NVFP4 merge. Merged and base NVFP4 ran at the same speed (54.5 vs 54.1 tok/s with MTP), while runtime LoRA without MTP halved it ([Shockem](https://huggingface.co/Shockem/Qwen3.8-27b-Terse-Coder-LoRA)). That result comes from a single author on vLLM, but it means the merge is a quality bet that must be measured.

The pipeline:

1. Merge in **fp32**, never bf16: W + 2·B·A.
2. Quantize straight from the fp32/fp16 merge with ModelOpt NVFP4.
3. Exclude `mtp.*`, embeddings and vision from quantization, and copy the base MTP tensors unchanged.
4. Confirm that the MTP accept length is above zero. A 0% acceptance is usually a packaging bug ([vLLM #36331](https://github.com/vllm-project/vllm/issues/36331)).

The pi adapter itself reports SWE-bench Pro hard-51 rising from 39.2% to 64.7% in BF16 on vLLM ([GGUF card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF)). The merged NVFP4 build should reproduce that gain on a subset before it replaces the BF16 path in any eval.

If you must test the dynamic route, run it on `RadixArk/Qwen3.8-27B-NVFP4`. Add `--lora-paths pi=harness-hub/Qwen3.8-27B-pi-adapted --max-lora-rank 32 --lora-target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj --max-loras-per-batch 1` to the command above ([LoRA docs](https://docs.sglang.io/advanced_features/lora.html)). Then check that greedy outputs differ from the base and match PEFT. vLLM has a reported case where LoRA on GDN hybrids silently did nothing ([vLLM #49354](https://github.com/vllm-project/vllm/issues/49354)).

## Inkling-2-Mini runs ~1.4–2× faster on the same card

Inkling-2-Mini is a ~26B-total / 3B-active MoE with native NVFP4/MXFP8 experts and a bundled 3-layer DSpark draft ([HF blog](https://huggingface.co/blog/inkling2mini)). Per token it moves far fewer bytes than the dense 27B Qwen, so its speed is a ceiling for Qwen, not a target. It needs the dedicated image `lmsysorg/sglang:inkling-2-mini`, because support was not in a regular release. Unlike Qwen, it runs **`--attention-backend fa4` on SM120** inside that image. The reported numbers:

| Setup | tok/s (batch 1) | Source |
|---|---|---|
| SGLang on RTX 5090, dense weights, BF16 KV, DFlash2 patch | **~285** (two requests: 469 combined) | [wjurkowlaniec](https://github.com/wjurkowlaniec/inkling-2-mini-rtx5090), one tester, flags unpublished |
| Basalt 0.5.7 on RTX 5090, DSpark, FP8 KV | 388 | same |
| vLLM on RTX 5090 | 169.3 | [Runpod](https://www.runpod.io/blog/inkling-2-mini-on-runpod) |
| SGLang template on RTX PRO 6000, speculation on | 180 (268 on code) | [Runpod](https://www.runpod.io/blog/inkling-2-mini-on-runpod) |

The best SGLang 5090 figure, ~285 tok/s, used a model-specific DFlash2 patch rather than the stock DSpark path. DSpark caps of 4 and 6 gave no gain over 8 ([wjurkowlaniec](https://github.com/wjurkowlaniec/inkling-2-mini-rtx5090)).

### Launch command: Inkling-2-Mini (assembled from sources, not tested locally)

```bash
docker run --rm --gpus '"device=<GPU-UUID>"' --ipc=host --shm-size=16g -p 127.0.0.1:30001:30000 \
  -e SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1 -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 \
  lmsysorg/sglang:inkling-2-mini python3 -m sglang.launch_server --model-path <inkling-2-mini> \
    --tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 --page-size 128 --kv-cache-dtype auto \
    --context-length 131072 --max-running-requests 1 --mem-fraction-static 0.86 \
    --grammar-backend xgrammar --reasoning-parser inkling --tool-call-parser inkling2 \
    --speculative-algorithm DSPARK --speculative-num-draft-tokens 8 \
    --speculative-dspark-lm-head-dtype mxfp8 --host 0.0.0.0 --port 30000
```

This adapts the RTX PRO 6000 (SM120) command from [Infatoshi/Inkling-2-Mini-heretic](https://huggingface.co/Infatoshi/Inkling-2-Mini-heretic) to 32 GB. Context and memory fraction are cut, `--enable-multimodal` is dropped, and the limit is one request. 131072 is the HF blog's DSpark context ([HF blog](https://huggingface.co/blog/inkling2mini)). Pin the image by digest, as the DGX Spark repos do ([cqingwang](https://github.com/cqingwang/Inkling-2-Mini)).

## Caveats to settle before relying on these numbers

Every Qwen speed figure was measured on the *base* model. The pi merge shifts the target away from what DFlash2, DSpark and the MTP head were trained on. Expect accept length to fall somewhere between "no change" and the 19–43% loss seen with heavier adapters ([PR #34337](https://github.com/sgl-project/sglang/pull/34337)), which puts realistic decode at roughly 120–180 tok/s. Several other points are open:

- **Image.** No source confirms that v0.5.23 reproduces the cookbook's 4.92 ms TPOT, or which FlashInfer version it ships. FlashInfer MTP planning needs a version newer than 0.6.15.post1, with `--attention-backend triton` as the fallback ([cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)).
- **Vision tower.** No SGLang equivalent of vLLM's `--language-model-only` was found, so it probably loads and takes VRAM.
- **Drafter conflicts.** Results contradict each other: an NVFP4 DSpark drafter was the best in one harness (180 tok/s) and the worst in another (~93 tok/s, accept 1.7) ([darksidewalker](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)). Benchmark the drafter against the exact merged checkpoint, on pi-harness-length prompts.
- **Uptime.** Driver ≥580 is required, and one report saw TTFT degrade 2.3× after hours of load until a restart ([darksidewalker](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)).
- **Inkling comparison.** It rests on one 5090 tester with unpublished flags.

## Conclusion

The LoRA, not the 5090, sets the limit. The hardware stack is settled, with community and official sources in agreement: NVFP4 W4A4, FP8 KV, bf16 GDN state, FlashInfer attention, and a learned drafter at batch 1. The real unknowns are the fidelity of a 4-bit merge and drafter acceptance on an adapted target. Settle both with two cheap measurements before any throughput tuning. First, check delta survival, ‖Q(W+Δ)−Q(W)‖ against ‖Δ‖, together with a held-out pi-harness subset against the BF16 adapter. Second, measure accept length for DFlash2, DSpark v2 and MTP on real 30–80K pi trajectories, not 8K benchmark prompts.

If the merge loses too much, the 5090 is the wrong card for this model at full fidelity. The BF16-plus-LoRA path, or the Q8_0 GGUF at about 3 GB of headroom, then belongs on larger memory. Inkling-2-Mini, at roughly 285 tok/s, remains the faster model on this single card.
