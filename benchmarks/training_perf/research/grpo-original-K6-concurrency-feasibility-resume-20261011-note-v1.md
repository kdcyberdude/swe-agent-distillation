# Original K6 concurrency: source feasibility, held

The same six independently reset rollouts can in principle overlap on one resident native actor without changing K6, provided all six use the same frozen policy epoch and retain their own seed, request history, tools, rewards and actual behavior-density records. This is a credible utilization opportunity, not an admitted implementation or measured gain. Concurrent requests can turn repeated B1 weight streaming into small-M native matrix operations; tool waits and unequal lengths mean the active batch need not remain six. Existing B1 fusion falls back for M>1 and supplies no batching speed evidence.

## What already exists

E2B's original cycle is explicitly sequential: `e2b-grpo-full-cycle-entry-v5.py:309–334` calls `collect_attempt(index, identity, cycle_id)` for indices 0..5, validates the full group, then learns/exports/reloads. A source successor could collect asynchronously and restore that exact index order before unchanged group validation and learning. No early optimizer update, selected subset, larger group, shared environment or policy reload while requests remain active is permissible. The current prospective actual-q protocol and its arithmetic are separate existing qualifications, not newly earned by this note.

The retained E2B base actor packet actually allows `max_num_seqs=6`, 4,096 batched tokens, 32,768 context and a 0.85 GPU-memory fraction. Its current diagnostic caller remains serial; graph capture sizes are `[1]`. More importantly, `e2b_chat_sampler_witness_v1.py:100–148` has one armed request and requires one request/logits row. Changing HTTP concurrency alone would violate that witness. The full collector also mutates process-global environment/providers: use isolated attempt processes or a specifically reviewed implementation, not unsafely threaded E2B collectors.

For 31B, `launch_fresh_grounded_K6_parent_v1.py:56–82` already defines all six seeds and permits one or two simultaneous episodes. `adapters/fresh_grounded_K6_group_entry_v1.py:198–221` uses an ordered executor map and requires unique rollout/request IDs, one snapshot/grader and one checkpoint before publishing K6. However, the original PP1/TP1 actor argv is literally `max_num_seqs=1`, 1,024 batched tokens, block size 16 and 4,831,838,208 KV bytes (`single5090_native_policy_actor_parent_v1.py:40–52`). Two tools/HTTP attempts do not establish two simultaneous decode rows. Current 31B M1 capture authorization is also request-specific and must be replaced by an explicit request-indexed witness contract.

## RNG and arithmetic

The classic native runner constructs a seeded generator per request (`gpu_model_runner.py:1300–1306`). InputBatch stores and moves that generator with its request during swaps/compaction (`gpu_input_batch.py:428–431,687,814–816`); native sampling draws each row's noise from its own generator (`topk_topp_sampler.py:464–486`). Discarded samples rewind that generator (`gpu_model_runner.py:3718–3726`). Explicit seeds disable the alternate FlashInfer path.

V2 stores seed by request index (`gpu/sample/states.py:40–62`) and calls Gumbel sampling with the expanded request mapping, seed and token position (`gpu/sample/sampler.py:302–344`, `gpu/sample/gumbel.py:100–125,177–184`). Unseeded requests use a separately generated seed and cannot stand in for the six original seeds. Preserve position, row movement, preemption/replay and actual committed-token semantics. Independent seeds preserve RNG ownership; changed batched kernels can change logits and therefore tokens. Exact token equality is a diagnostic, not a substitute for numerical and behavior-density qualification.

## Capacity gate

Current single-GPU allocation is GPU0, a 32 GiB 5090, with exact root UUID/owner/lease admission required. This note has not measured free VRAM, KV pages, graphs or runtime peaks. E2B's retained represented QKV widths are sliding Q=2,048/K=V=256 and full Q=4,096/K=V=512, H=1,536; these widths alone do not identify the number of allocated cache layers. 31B's retained descriptors establish H=5,376, 60 layers and dense W4 Marlin, but omit the complete KV-head/head-dimension/shared-layer map needed here.

For dense BF16 KV, an unpadded layer page is `block_size × KV_heads × (K_head_dim+V_head_dim) × 2` bytes, with native padding and cache-group pooling also charged. Full attention needs `ceil(context/block_size)` pages/request. Sliding cache uses the installed window/in-flight-block bound; if the hybrid allocator is disabled, it may allocate as full attention. Gemma4 shared layers alias a prior cache and must not be counted twice (`gemma4.py:417–420,485–505`; `gpu_model_runner.py:7558–7582`; `kv_cache_interface.py:479–571,807–851`). Six independent contexts multiply the nonshared per-request bound; identical-prefix reuse is conditional and must not be assumed after tool divergence.

The smallest missing capacity metadata is the source-bound per-layer KV specification (heads, K/V dimensions, dtype, shared targets, full/sliding type/window, padded page bytes), allocated group pages, free-page watermark, effective context/batched-token limits and actual model+adapter+graph memory. No model/config payload was opened to invent these values. The 31B 4.5 GiB KV pool is not proof of six 32k contexts. Six Docker episodes also require a new host budget: the original collector formula gives 14 CPUs, 52 GiB and six 8 GiB Docker limits before actor/summary overhead; its current CLI admits only one/two. Retained feasibility evidence warns of 31 total CPUs with the original service set. Direct PCIe P2P does not make one actor's batching free or supply peer atomics; no multi-GPU redesign is assumed.

## Smallest useful next probe

Prepare a native-only, default-off concurrency-two cohort before M6: all six predeclared original first ACTING request bodies/seeds in three pairs, same checkpoint/adapter/FP32 head, neutral sampling, tool/chat protocol and original per-request output/context caps. First earn a request-indexed sampler/capture witness and a statically bounded two-context KV/graph envelope. Reuse the original isolated actor lifetime proposal (GPU0, three CPUs: child two/parent one, RAM 50 GiB, arm 240 s, parent/queue 500 s); reject unless the new capacity bound fits those limits. This proposal does not authorize dispatch. Record actual concurrent row counts, per-request sampling/committed actions/raw-q, preemption, memory, cleanup and native matrix implementation. Stop on any identity/density/cap failure; retain all six results in original index order. Do not silently shorten outputs to force fit.

This request screen is not six completed rollouts or a genuine learner cycle. Only after capacity and numerical/density checks pass should isolated complete episodes be overlapped, retaining all original tools/reset/grader/summary behavior and original global K6 objective/normalization. Whole-cycle timing must include collection, real rewards, genuine informative learner update, export and fresh actor/Adam/RNG reload; a zero-variance group still needs its original zero-update label. Current graph1/batched numerical/whole-cycle/quality/performance eligibility remains held.

## Primary-source pins and scope

All locations above are repository-relative under `benchmarks/.venv/lib/python3.12/site-packages/vllm/` unless explicitly named otherwise. Read-only source inspection used CPU45, empty CVD and math threads one; no framework, model/header/tensor/DSO/rawtrace/archive, network, service, GPU, queue or lease actions. The following complete named primary-source bytes were independently hashed (less than 1 MiB altogether); this is source evidence, not runtime validation:

| Source | SHA256 |
|---|---|
| `benchmarks/training_perf/research/e2b-grpo-full-cycle-entry-v5.py` | `21f6670b3ce9093bb342723baedcbdb972545ac87d21007e77c07391e3126fcd` |
| `benchmarks/training_perf/research/e2b_chat_sampler_witness_v1.py` | `a8a7fe3f143a1fefe20fe6cb8298d417cf51658a877c87a73cfd6d75ee73de22` |
| `grpo_workstation_lab/orchestration/single5090_native_policy_actor_parent_v1.py` | `38e2bbad84bfd26d48f53169ac58b6c3e32f3f2247b2d8b51eb04b1f1fcabf80` |
| `grpo_workstation_lab/orchestration/launch_fresh_grounded_K6_parent_v1.py` | `51470048e3e3b2a3a4e5089f5ac8d3022718e966e826cae30848adc69740ec09` |
| `grpo_workstation_lab/adapters/fresh_grounded_K6_group_entry_v1.py` | `d21fe32217283f50ce6ba9f524d28be5db884afe044a85051d631186751f7c91` |
| `v1/core/sched/scheduler.py` | `c1db45f3bbad3a875dd8638331b8870c4380ac1ab4734265ba5c863833a82884` |
| `v1/worker/gpu_model_runner.py` | `87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51` |
| `v1/worker/gpu_input_batch.py` | `18cf455c9d0eea61cc581c7932f2e6cd09786914e82dd35eef1c1430da359a0f` |
| `v1/sample/ops/topk_topp_sampler.py` | `13ea4359832bc914492330958ec4f5ac140f408b8f410cc05c6eaf7ddcd70be4` |
| `v1/worker/gpu/sample/states.py` | `4e3671f93695ba5a48fad7d2d13beb231ac8741034904ed5a15d9f7b9b86662e` |
| `v1/worker/gpu/sample/gumbel.py` | `3ec1df510bdad13e8b0a457b5b67c98affdf6e57369e56cb471246cc8f40dd34` |
| `v1/worker/gpu/sample/sampler.py` | `832c9945d201a1e730ff9b4b52076aa83bd4a5064e1e4cfea952cf84d4a8d1f0` |
| `v1/kv_cache_interface.py` | `1cf202f1a44d5bc5c3832b70b41507687ecceea3784e67a4f003bc0210d6eecb` |
| `model_executor/models/gemma4.py` | `16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3` |
