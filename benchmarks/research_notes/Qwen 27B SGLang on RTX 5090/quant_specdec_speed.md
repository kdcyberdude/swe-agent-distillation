# Qwen3.8-27B on a single RTX 5090: quantization and speculative decoding for fastest batch-1 decode (SGLang focus)

Research only (web sources, retrieved 2026-11-27). Nothing was run locally. "Measured" means a figure the source reports as measured on real hardware. "Estimated" means a calculator, prediction, or unverified claim. Most sources are community blogs and model cards, not controlled benchmarks. Their harnesses differ, so compare figures only within one source/table.

Arithmetic used below (mine, not sourced): 16 full-attention layers x 64 KiB/token in BF16 means about 32 KiB/token with FP8 KV. So 128K context needs about 4 GiB of FP8 KV (8 GiB BF16), plus GDN state slots (78.4 MB bf16 / 153.9 MB fp32 per slot, per the SGLang cookbook) plus the drafter.

## Q1. Which quantized checkpoints exist, their sizes, SGLang NVFP4 support on sm_120, quality, and MTP retention?

### Takeaway
NVFP4 (W4A4, ModelOpt or compressed-tensors) is the format to use on the 5090. Checkpoints run about 17.9–22 GB, quality is statistically tied with BF16 on the reported evals, and SGLang v0.5.19 runs it on sm_120 with FlashInfer. Official Qwen FP8 (~28.5 GB) leaves no room for a useful context on 32 GB. Whether the MTP head survives depends on the export: NVIDIA's card doesn't mention it, several community builds keep it, and the gittensor build deletes it.

### Cited Findings
**Checkpoints and sizes**
- `Qwen/Qwen3.8-27B-FP8` (blockwise FP8) is ~28.5 GB of weights. The SGLang cookbook says it is "not serviceable beyond bs≤2 on 32 GB cards" and recommends NVFP4 (~16.5 GB weights) for RTX 5090-class GPUs. — [SGLang cookbook Qwen3.8-27B](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- The cookbook lists three NVFP4 W4A4 exports. `RadixArk/Qwen3.8-27B-NVFP4` has an FP4 lm_head. `RadixArk/Qwen3.8-27B-NVFP4-BF16-LMHead` keeps a BF16 lm_head and is ~1.7 GB larger. `nvidia/Qwen3.8-27B-NVFP4` is 21.9 GB on disk. — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- `nvidia/Qwen3.8-27B-NVFP4` (ModelOpt v0.48.0) puts the MLP and lm_head in NVFP4 and the self-attention and linear-attention layers in FP8. It was calibrated with Local-Hessian on 2,048 samples, uses FP8 KV in its serve commands, and was tested on GB300. The card doesn't mention MTP or sm_120. — [HF nvidia/Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)
- `gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090` is NVFP4 W4A4 (group 16, ModelOpt) with an NVFP4 lm_head (0.72 GB vs 2.54 GB in BF16). It is 17.92 GB. The MTP head was removed (~0.85 GB), but the `pre-final` branch keeps it. A matching drafter, `gittensor-model-hub/Qwen3.8-27B-DSpark-NVFP4`, is 1.41 GB. — [HF gittensor card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090)
- Size comparison from the same author: their build 17.92 GB, QUASAR (NVFP4 except a BF16 lm_head, quantization-aware distilled) 19.7 GB, NVIDIA 21.0 GB. The NVIDIA build keeps attention and GDN in FP8, which is about 22% of linear weights. — [jared-hpc NVFP4 post](https://jared-hpc.com/posts/nvfp4-qwen38-27b-rtx5090/)
- `unsloth/Qwen3.8-27B-NVFP4` (Unsloth Dynamic V3.0 preview, compressed-tensors) has an FP8 lm_head. Its card says it works in SGLang "only with v0.5.19" and that MTP is available. — [HF unsloth NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4)
- Other community NVFP4 builds: `axteam/Qwen3.8-27B-NVFP4` (W4A4 compressed-tensors, keeps MTP, ~26.6 GB on disk per the search snippet), `dbrasdasilva/Qwen3.8-27B-NVFP4-MTP` (keeps MTP and vision), `TelperionAI/Qwen3.8-27B-NVFP4-AWQ-GPTQ` (MTP head in BF16), `pottokao/...-NVFP4-MTP-2x16GB` (MTP in BF16), and `utautako/...-NVFP4-MTP-Q8attn-GGUF` (llama.cpp, keeps MTP). — [HF search results: axteam](https://huggingface.co/axteam/Qwen3.8-27B-NVFP4), [dbrasdasilva](https://huggingface.co/dbrasdasilva/Qwen3.8-27B-NVFP4-MTP), [TelperionAI](https://huggingface.co/TelperionAI/Qwen3.8-27B-NVFP4-AWQ-GPTQ), [pottokao](https://huggingface.co/pottokao/Qwen3.8-27B-NVFP4-MTP-2x16GB), [utautako GGUF](https://huggingface.co/utautako/Qwen3.8-27B-NVFP4-MTP-Q8attn-GGUF) (search snippets only, not fetched)
- W4A16 AWQ exists only for abliterated variants in the results I found, e.g. `twolven/Qwen3.8-27B-abliterated-AWQ-MTP`, which keeps MTP. — [HF twolven](https://huggingface.co/twolven/Qwen3.8-27B-abliterated-AWQ-MTP) (snippet)
- One author measured five 4-bit builds at 18.21–26.37 GiB loaded. The NVFP4 build used ~23 GB in vLLM, against the ~14–15 GB they expected. — [DEV Community, kohei_wada](https://dev.to/kohei_wada/qwen38-27b-measured-on-an-rtx-5090-and-why-vllm-didnt-work-2m14)
- Sibling Qwen3.6-27B: official `Qwen/Qwen3.6-27B-FP8` (~27 GB) and `nvidia/Qwen3.6-27B-NVFP4` (~22 GB). — [SGLang Qwen3.6 cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.6)

**SGLang NVFP4 on sm_120**
- The cookbook was measured on SGLang v0.5.19 and covers the RTX 5090. Its sm_120 settings: use `--attention-backend flashinfer` (`trtllm_mha` is SM100-only), and note that the linear-attention prefill uses the Triton path because the FlashInfer GDN prefill fast path gates on SM100. On H200 (SM90), NVFP4 falls back to Marlin W4A16. The page doesn't name the CUTLASS FP4 GEMM backend. — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- A 5090 SGLang recipe repo mentions "Blackwell SM120 FlashInfer FP4 GEMM" and uses image `lmsysorg/sglang:nightly-dev-cu13-20260830-a1fe4e30`. — [darksidewalker repo](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)
- sm_120 kernel notes: the 5090 uses `mma.sync` (no tcgen05 or TMEM). NVFP4 and MXFP4 run via `kind::mxf4nvf4.block_scale` at 2x the Ada FP8 rate. Measured NVFP4-vs-MXFP8 GEMM cost ratios were 1.54–2.13x. Decode reached ~1.55 TB/s, ~87% of the 1.79 TB/s peak. — [jared-hpc](https://jared-hpc.com/posts/nvfp4-qwen38-27b-rtx5090/)
- The Qwen3.6 cookbook lists NVFP4 TP=1 only for B200/B300 and doesn't mention the 5090. 5090 support is newer, in the Qwen3.8 cookbook. — [SGLang Qwen3.6 cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.6)

**Quality**
- NVIDIA NVFP4 vs BF16: GPQA Diamond 88.01 vs 88.92, Terminal-Bench 74.02 vs 75.56, AA-LCR 73.38 vs 72.63, MMMU-Pro 74.86 vs 75.14, SciCode 48.41 vs 47.93, IFBench 78.93 vs 80.07 (temp 1.0, 262K context). — [HF nvidia NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)
- Matched 328-item eval: gittensor 79.0% (CI 74.2–83.0), QUASAR 80.2%, NVIDIA 78.7%, a statistical tie. AA-LCR was 55/100 for all three (proxy judge). No KLD was reported. — [gittensor card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090), [jared-hpc](https://jared-hpc.com/posts/nvfp4-qwen38-27b-rtx5090/)
- Counter-evidence: one custom NVFP4 checkpoint passed smoke tests but looped on a ~79K-token trajectory. A wrong RMSNorm fold for AWQ scales halved gate/up activations. In an FP8/NVFP4 comparison, NVFP4 changed 19 of 64 top-1 decisions and failed that author's predefined thresholds. — [Yanshuo Chen blog](https://chenyanshuo.com/blog/qwen38-5090.html)
- Anecdote: the Chinese community found a Q5 GGUF produced buggy frontend code where BF16 was clean. — [Wisely Chen transcript](https://en.wiselychen.com/en/youtube-qwen38-27b-rtx5090-sglang-vllm-mtp-transcript/)

### Inferences
- FP8 rules itself out for the 64K–128K goal. 28.5 GB of weights plus ~4 GiB of FP8 KV for 128K plus GDN state exceeds 32 GB, and even 64K (~2 GiB) leaves no room for a drafter or CUDA graphs. This matches the cookbook's "bs≤2" warning.
- Decode is bandwidth bound (~87–92% of peak), so smaller weights give faster decode. Fully NVFP4 builds with an FP4 lm_head (~17.9 GB) decode faster than NVIDIA's FP8-attention mix: 86.8 vs 69.5 tok/s in vLLM in one same-box test.
- If native MTP is wanted, pick an export that keeps the MTP head (RadixArk per the cookbook's EAGLE path, unsloth, dbrasdasilva, the gittensor `pre-final` branch). If DSpark or DFlash2 is used, the MTP head is dead weight and can be dropped.

### Gaps
- No KLD-vs-BF16 numbers for any Qwen3.8-27B quant were found.
- Exact on-disk size of the RadixArk NVFP4 export wasn't confirmed. The cookbook's "~16.5 GB weights" is approximate.
- No AWQ/GPTQ int4 (W4A16) speed numbers on the 5090 for Qwen3.8 in SGLang. Search snippets are inconsistent on axteam's size (26.6 GB is implausible for W4A4 unless vision or BF16 parts are large), so it is unverified.
- No source said whether the official Qwen FP8 checkpoint keeps the MTP head.

## Q2. Speculative decoding in SGLang for this family: MTP, EAGLE3, DFlash/DSpark, n-gram, and hybrid-state handling

### Takeaway
SGLang v0.5.19 supports native MTP (`EAGLE`/`NEXTN`), DSpark (`DSPARK`, RadixArk drafter, gamma=7) and DFlash2 (`DFLASH`, block 8) on the hybrid GDN model. The hybrid state is handled with `--mamba-radix-cache-strategy`, `--mamba-ssm-dtype`, explicit mamba cache sizing, and optionally ReplaySSM. At batch 1, the learned drafters (DFlash2, or a target-matched NVFP4 DSpark v2) beat native MTP: acceptance ~2.9–4.3 vs ~2.4–2.8, for 1.7–2.0x over no-spec.

### Cited Findings
- Cookbook batch-1 settings (ISL 8192 / OSL 1024, concurrency 1). MTP: `--speculative-algorithm EAGLE` (NEXTN is an alias) `--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`. DSpark: `--speculative-algorithm DSPARK --speculative-draft-model-path RadixArk/Qwen3.8-27B-DSpark`, with no num-draft-tokens; gamma is inferred from the checkpoint as 7 (verify window 8). DFlash2: `--speculative-algorithm DFLASH`, drafter `incoai/Qwen3.8-27B-DFlash2`, `--speculative-num-draft-tokens 8`. EAGLE3 isn't mentioned. — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- Hybrid-state flags from the cookbook:
  - `--mamba-radix-cache-strategy`: `extra_buffer` (S=5), `extra_buffer_lazy` (S=4), or `--disable-radix-cache` (S=1).
  - `--mamba-ssm-dtype`: float32 (153.9 MB/slot) or bfloat16 (78.4 MB/slot).
  - `--max-mamba-cache-size` = concurrency x S.
  - `--mamba-full-memory-ratio`: the default of 0.9 over-provisions the KV pool. The formula is `(S+D) x state_bytes / (L x kv_bytes_per_token)`.
  - `--enable-linear-replayssm-spec` keeps draft intermediates on a fixed ring (D=0).
  - `--chunked-prefill-size 2048` is the general recommendation for hybrid GDN; use 1024 for DFlash2.
  - `--mem-fraction-static`: 0.90 no-spec, 0.93/0.94 EAGLE (bf16/fp32 state), 0.91 DFlash2, 0.88–0.92 DSpark.
  - MTP with FlashInfer needs FlashInfer newer than 0.6.15.post1; otherwise use `--attention-backend triton`.

  — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- For Qwen3.6, community recipes needed `SGLANG_ENABLE_SPEC_V2=1` and a mamba `extra_buffer` strategy. One EAGLE3 drafter README says SGLang rejects spec decoding with radix cache without it. An EAGLE3 drafter exists for Qwen3.6 (`Ex0bit/Qwen3.6-27B-PRISM-EAGLE3`). — [search summary citing raydelossantos GPTQ card](https://huggingface.co/raydelossantos/Qwen3.6-27B-GPTQ-Int4), [Ex0bit EAGLE3 README](https://huggingface.co/Ex0bit/Qwen3.6-27B-PRISM-EAGLE3/blob/main/README.md) (snippets, not fetched)
- One author found that GDN snapshots for spec verification used ~0.5 GiB and replaced them with ReplaySSM. A 256K depth-3 NativeMTP run went OOM. An MTP3 attempt on the FP8 XQA verify path hit an uninitialized target mask. — [Yanshuo Chen blog](https://chenyanshuo.com/blog/qwen38-5090.html)
- On the mamba slot count: at 4/5 slots, eviction-recompute stalls dropped decode to 3–14 tok/s, so that recipe defaults to 8 slots. Lazy mamba plus PD-disaggregation hits a hard assert. DFlash2DraftModel landed upstream on 2026-08-19 and needs a nightly. — [darksidewalker repo](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)
- Acceptance lengths on the 5090, held-out 240-prompt harness: built-in MTP 2.758 (drafter 5.53 GB as counted there), stock RadixArk DSpark 2.421, DSpark BF16 2.717, DSpark NVFP4 v1 2.761, DSpark NVFP4 v2 2.904. On agentic tool calling, DSpark v2 reached 3.891. — [gittensor card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090)
- Matched 32K suite: DFlash2 accept length 2.95, DSpark v2 2.05, vLLM native MTP 2.29. — [suhailmohebi](https://suhailmohebi.com/insights/rtx-5090-llm-serving/)
- Cookbook: DFlash2 (bf16 state) reaches 4.92 ms median TPOT (~203 tok/s) at accept length 4.29 on the RTX 5090, described as the best result on this card. — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- Workload dependence of DSpark (SparkInfer bench, short context): chat accept length tau=2.32 (1.80x), code 6.78 (4.32x), math 4.36, JSON 4.60. — [gittensor card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090)
- Drafter acceptance falls at long context (DFlash2 ~3.08 vs ~4.0 median). One long-context request ran at ~86 tok/s against ~260 short. — [darksidewalker](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)
- vLLM MTP acceptance: MTP-2 ~69% average (first token 79–80%, second 58–59%), mean accepted length 2.38. — [Wisely Chen](https://en.wiselychen.com/en/youtube-qwen38-27b-rtx5090-sglang-vllm-mtp-transcript/)
- llama.cpp: MTP gave ~+20% at short context and was slower than no-MTP beyond ~100K. — [Wisely Chen](https://en.wiselychen.com/en/youtube-qwen38-27b-rtx5090-sglang-vllm-mtp-transcript/)
- One drafter result conflicts with the gittensor finding: in a community test, the DSpark BF16 drafter reached ~171 tok/s (accept ~4.0), while the DSpark NVFP4 drafter reached ~93 tok/s (accept ~1.7). — [darksidewalker](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)
- An arXiv paper on spec verification for GDN hybrids exists (TreeWY) but was not read. — [arXiv 2608.20961](https://arxiv.org/pdf/2608.20961)

### Inferences
- For batch 1, recommended SGLang settings are `--max-running-requests 1`, `--mamba-radix-cache-strategy extra_buffer_lazy` (or disable radix cache for S=1 to maximize KV), `--mamba-ssm-dtype bfloat16`, an explicit `--max-mamba-cache-size`, and `--kv-cache-dtype fp8_e4m3`. Avoid too few slots: the 3–14 tok/s stalls appeared at 4/5 slots under multi-path load.
- Drafter quality depends on matching the served target and format (the DSpark NVFP4 v1/v2 vs stock gap, and the conflicting darksidewalker result). Benchmark the chosen drafter against the exact target checkpoint.
- For long-context agentic work (prompts of 64K+), expect drafter acceptance and speedup to shrink. MTP held 3.98/4 acceptance at 128K in one SGLang fork (see Q3), so MTP may be more robust at long context. This is an inference from two different sources.

### Gaps
- No n-gram (`--speculative-algorithm NGRAM`) figures for this model.
- No EAGLE3 numbers for Qwen3.8-27B; the cookbook doesn't list one.
- `incoai/Qwen3.8-27B-DFlash2` drafter size was given only as ~3.6 GB BF16 by the darksidewalker repo; the cookbook didn't state it.
- The SGLang flag name changed between versions (`--mamba-scheduler-strategy` in Qwen3.6 community recipes, `--mamba-radix-cache-strategy` in the cookbooks). Check `--help` on the installed version.

## Q3. Concrete reported tok/s numbers with full config (5090 and siblings)

### Takeaway
The best measured batch-1 SGLang figures on one RTX 5090 run about 140–206 tok/s for NVFP4 plus a learned drafter (DFlash2 or DSpark v2). No-spec NVFP4 runs about 86–97 tok/s and native MTP about 114–153 tok/s. The 206.1 tok/s headline is vendor-reported (SGLang on X) and was not verified. Recommendation: an NVFP4 W4A4 target with FP4 lm_head (~18 GB), FP8 KV, and bf16 GDN state, on SGLang v0.5.19 or a recent nightly. Use DFlash2 for maximum speed, or DSpark NVFP4 v2 if the drafter must stay small to fit 128K+. Fall back to native MTP (steps 3 / topk 1 / draft 4) when long-context robustness matters.

### Cited Findings
**RTX 5090, SGLang (all measured unless noted)**
- **206.1 tok/s** decode with NVFP4 plus DSpark at Day-0 launch. This is vendor-reported, the tweet wasn't fetched, and its config is unknown. — [SGLang on X](https://x.com/sgl_project/status/2088281320422322413), [Qwen on X](https://x.com/Alibaba_Qwen/status/2088293486995087461)
- **~203 tok/s** (4.92 ms median TPOT, my conversion) for DFlash2 with bf16 state, accept 4.29, ISL 8192 / OSL 1024, concurrency 1, SGLang v0.5.19. — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- **152.9 / 144.5 tok/s/user** for NVFP4 plus EAGLE (MTP), fp32 vs bf16 state. **106.3 / 116.1** for FP8 plus EAGLE (fp32 / bf16). The page doesn't name the hardware for these rows. — [SGLang cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- No-spec KV capacity on the 5090 is 97,280 tokens with bf16 state vs 68,588 with fp32. — same
- gittensor NVFP4 (17.92 GB), SGLang 0.5.18/latest, FP8 KV, 24 prompts x 256 tokens, temp 0, thinking off:
  - No spec: **85.8 tok/s**, max context 320,960.
  - DSpark v2 NVFP4 drafter (1.41 GB, block 7): **161.7 tok/s** (1.89x), max context 165,169.
  - Full launch flags: `--kv-cache-dtype fp8_e4m3 --attention-backend flashinfer --chunked-prefill-size 2048 --mamba-radix-cache-strategy extra_buffer_lazy --mamba-ssm-dtype bfloat16 --mem-fraction-static 0.90 --max-running-requests 2 --max-mamba-cache-size 12 --speculative-algorithm DSPARK --speculative-dspark-block-size 7 --speculative-draft-model-quantization modelopt_fp4 --context-length 262144`

  — [gittensor card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090)
- Same author, held-out 240-prompt harness. The engine is not stated per row (likely SparkInfer or SGLang):

  | Profile | tok/s |
  |---|---|
  | No spec | **88.45** |
  | Built-in MTP | **136.90** |
  | Stock DSpark | **139.35** |
  | DSpark BF16 | **141.99** |
  | DSpark NVFP4 v1 | **150.74** |
  | DSpark NVFP4 v2 | **180.30** (2.04x) |

  RadixArk with the same SGLang flags: 73.7 no spec, 148.0 with its own drafter. — [gittensor card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090), [jared-hpc](https://jared-hpc.com/posts/nvfp4-qwen38-27b-rtx5090/)
- Matched 32K suite (1K generation, concurrency 1, FP8 KV, ModelOpt NVFP4; versions not stated):

  | Profile | tok/s | VRAM |
  |---|---|---|
  | SGLang DFlash2 | **139.7** | 29,150 MiB |
  | SGLang DSpark v2 | **110.2** | 26,494 MiB |
  | vLLM native MTP | **100.8** | 30,293 MiB |
  | vLLM no spec | **84.5** | — |

  An older unmatched DFlash run on a 512-token test reached 203.1. A DSpark run collapsed from ~109 to 19 tok/s when an 8,192-token prefill chunk disabled the draft CUDA graph. — [suhailmohebi](https://suhailmohebi.com/insights/rtx-5090-llm-serving/)
- darksidewalker recipe: NVFP4 with lm_head FP4 (`Qwen3.8-27B-NVFP4-RTX5090-LMHead4`), FP8 KV, context 80,000, mem-fraction 0.90, ~30.6 GB VRAM, `--max-running-requests 1`, `--max-mamba-cache-size 8`, `extra_buffer_lazy`, bf16 SSM. These are Grafana gen_throughput figures, not a controlled benchmark:

  | Drafter | Median tok/s | Peak tok/s |
  |---|---|---|
  | DFlash2 (block 8) | **221** | 277 |
  | DSpark BF16 | 126 | ~300–323 |

  — [darksidewalker](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell)
- RadixArk NVFP4, SGLang, NEXTN 1 step / topk 1 / 2 draft tokens, radix cache off, mem-fraction 0.98: **113.75 tok/s** at 1 user (512 tokens x 3 runs, acceptance 78–88%) and 425.44 total at 4 users (~106–109 per user). Only ~1.2–1.3 GB VRAM stays free. — [Wisely Chen](https://en.wiselychen.com/en/youtube-qwen38-27b-rtx5090-sglang-vllm-mtp-transcript/)
- SGLang fork with FlashInfer overlay, custom NVFP4 checkpoint (MTP in FP8/W4A16), CUDA 13.0, FlashInfer 0.6.17:

  | Run | tok/s |
  |---|---|
  | MTP serving profile, 128K prompt + 512 generated (graphs + ReplaySSM) | **166.6** |
  | NativeMTP depth 3, eager, 128K + 1,024 (accept 3.98/4) | **143.7** |
  | Target-only baseline | 64.2 |
  | Eager vs graph, 128K + 128 | 81.57 vs 140.61 |
  | Eager vs graph, 240K + 128 | 53.30 vs 81.42 |
  | 240K prompt + 20K output | 125.4 |

  — [Yanshuo Chen blog](https://chenyanshuo.com/blog/qwen38-5090.html)

**RTX 5090, other engines**
- vLLM 0.27.1 NVFP4 (RadixArk), max-model-len 32768, 1 user: no MTP **57.83**, MTP-1 **85.63**, MTP-2 **100.33** tok/s. — [Wisely Chen](https://en.wiselychen.com/en/youtube-qwen38-27b-rtx5090-sglang-vllm-mtp-transcript/)
- vLLM same-box decode: gittensor 86.8, QUASAR 78.5, NVIDIA 69.5 tok/s. Unsloth NVFP4 in an earlier vLLM run: 42.4. vLLM at 244K context: 63.5. — [jared-hpc](https://jared-hpc.com/posts/nvfp4-qwen38-27b-rtx5090/), [gittensor card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090)
- vLLM native MTP, draft tokens 3 to 4: 112.8 to 120.5 tok/s. — [suhailmohebi](https://suhailmohebi.com/insights/rtx-5090-llm-serving/)
- vLLM 0.27.1 NVFP4 with `--enforce-eager`: 27.8 tok/s (CUDA-graph OOM otherwise). — [DEV Community](https://dev.to/kohei_wada/qwen38-27b-measured-on-an-rtx-5090-and-why-vllm-didnt-work-2m14)
- SparkInfer v0.5.5 (custom engine), gittensor NVFP4, int8 KV: no spec 92.9 (~74 at 360K), plus DSpark 264.8 overall on the bench harness (up to 420.2 on code). — [gittensor card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090)
- ollama 0.32.13, q4: 124–149 tok/s (143 at 262K context, 29.2 GB). The spec setting isn't stated, but these figures are well above the q4 bandwidth bound, which suggests MTP is on. — [DEV Community](https://dev.to/kohei_wada/qwen38-27b-measured-on-an-rtx-5090-and-why-vllm-didnt-work-2m14)
- llama.cpp Q4_K_M at 4K: 5090 **71.3**, 4090 **43.8**, 3090 39.0 tok/s. — [llm-speed](https://llm-speed.com/m/qwen3-8-27b) (search snippet)
- llm-bench "ninfer" runs: 156.8 and 143.1 tok/s (median 155.2), config not fetched. — [llm-bench 156.8](https://llm-bench.io/benchmarks/cmun0ljch009201o0ux8x297o), [llm-bench 143.1](https://llm-bench.io/benchmarks/cmun080tv008o01o0sdf32oem) (snippet)
- llama.cpp NVFP4 plus MTP: ~142 tok/s average (snippet, not fetched). — [DataCamp tutorial](https://www.datacamp.com/tutorial/how-to-run-qwen3-8-27b-locally)
- Estimates, not measurements: willitrunai ~81.8 tok/s at Q4_K_M; modelfit 55 tok/s at Q8; contextstudios "148–200+ t/s with NVFP4 + spec". — [willitrunai](https://willitrunai.com/can-run/qwen-3.8-27b-on-rtx-5090-32gb), [modelfit](https://modelfit.io/can-i-run/qwen3.8-27b-q8-on-rtx-5090/), [contextstudios](https://www.contextstudios.ai/blog/qwen-3-8-27b-hardware-guide)

**Siblings (Qwen3.6-27B)**
- RTX 5090, vLLM with sm_120 kernels, NVFP4 (Peutlefaire): ~92 tok/s decode at 200K context, plus a headline 158 tok/s the README doesn't reconcile. — [devnen qwen3.6-windows-server](https://github.com/devnen/qwen3.6-windows-server)
- RTX PRO 5000 Blackwell 48 GB, vLLM 0.20.2, ModelOpt NVFP4, FP8 KV: MTP n=3 97.8 tok/s (87.8% acceptance), n=6 120.9 tok/s (78.2%). — same
- RTX 3090, vLLM, AutoRound INT4: ~72 tok/s short-prompt (MTP 3). The long-prompt MTP sweep peaked at n=6 with 64.5 tok/s. — same
- RTX 5090, llama.cpp NVFP4-MTP GGUF: 74.4 tok/s without MTP and 90.8 with MTP (n-max 4), ~115 on natural workloads (snippet). — [LibertAIDAI GGUF](https://huggingface.co/LibertAIDAI/Qwen3.6-27B-NVFP4-MTP-GGUF)
- RTX PRO 6000: ~58 tok/s for non-MTP NVFP4 vs ~100 for MTP builds (snippet, card not fetched). — [sakamakismile Qwen3.6-27B-NVFP4](https://huggingface.co/sakamakismile/Qwen3.6-27B-NVFP4)
- DGX Spark: NVFP4-MTP 21.02, FP8-MTP 19.50, AWQ-MTP 25.45 tok/s (snippet). — [openzeka whitepaper](https://whitepapers.openzeka.com/papers/qwen3.6-27b-dgx-spark-benchmark/)
- RTX Spark, SGLang main, 35B-A3B NVFP4: 75 tok/s (a different model). — [SGLang Qwen3.6 cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.6)

### Inferences
- **Best batch-1 combo (recommended):** NVFP4 W4A4 target with FP4 lm_head (gittensor 17.92 GB or RadixArk NVFP4) in SGLang v0.5.19 or a nightly, with `--kv-cache-dtype fp8_e4m3 --attention-backend flashinfer --mamba-ssm-dtype bfloat16 --mamba-radix-cache-strategy extra_buffer_lazy --max-running-requests 1`, plus a learned drafter:
  - **DFlash2** (`incoai/Qwen3.8-27B-DFlash2`, `--speculative-num-draft-tokens 8`, `--chunked-prefill-size 1024`) has the highest measured matched figures: ~140 tok/s at 32K, ~203 per the cookbook at 8K ISL. But its ~3.6 GB BF16 drafter limited one recipe to 80K context at 30.6 GB.
  - **DSpark NVFP4 v2** (1.41 GB, block 7) reached 161.7–180 tok/s with 165K max context, which is the best fit for "128K ideally". The matched 32K suite measured it lower (110.2), so expect variance.
  - **Native MTP** (`EAGLE`, steps 3 / topk 1 / draft 4) at ~114–153 tok/s needs no extra drafter download. It is the most robust at long context (3.98/4 acceptance at 128K in one fork), but it needs an MTP-retaining checkpoint and FlashInfer newer than 0.6.15.post1.
- Expect a realistic sustained 140–180 tok/s on mixed/chat workloads. 200+ appears only on short-context, code/JSON-heavy or vendor runs.
- Context budget with a drafter: 17.9 GB weights + 1.4 GB DSpark + ~4 GiB FP8 KV at 128K + bf16 state slots fits under ~29–30 GB, consistent with the measured 165K max. With DFlash2 (3.6 GB), 128K is likely tight. This is my estimate from sizes, not measured.

### Gaps
- The SGLang/Qwen 206.1 tok/s tweet config (DSpark settings, context, prompt) could not be retrieved.
- No measured SGLang batch-1 numbers for Qwen3.8-27B on the RTX 4090, RTX PRO 6000 or B200. The 4090 has no FP4 tensor cores, and FP8 or Q4 is the only option there (llama.cpp Q4_K_M 43.8 tok/s).
- No Artificial Analysis or r/LocalLLaMA thread with Qwen3.8-27B 5090 numbers was found.
- No apples-to-apples harness compares DFlash2, DSpark v2 and MTP at 64K–128K context in SGLang.
