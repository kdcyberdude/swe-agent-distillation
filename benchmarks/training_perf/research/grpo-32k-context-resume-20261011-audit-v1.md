# Small and large GRPO: combined 32K audit

Target is **32,768 combined prompt + reasoning + output tokens**, including the
rendered chat template, tools and special tokens. This is already explicit in
`grpo_workstation_lab/AGENTS.md`, `data/HARNESS_README.md`, and
`grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json`.
The balanced boundary is 16,384 rendered prompt plus 16,384 generated tokens.
It does not require every task request to generate 32K or to pad short prompts.
Root owns the shared budget helper; this audit deliberately adds no duplicate.

## Current source paths and gaps

| Route | Current exact source/config | Finding |
|---|---|---|
| Small actor | `benchmarks/training_perf/research/e2b-grpo-eight-request-resume-20261008-packet-v1.json` | Native BF16 actor max_model_len32768, TP1, maxseq6, prefill4096; original eager/no-async baseline. Native M2/graph measurements are separate cohorts, not a completed32K learner cycle. |
| Small learner | `e2b_offpolicy_admission_v1.py:135` | Hard equality `learner_sequence_max==8192`; every represented segment must be <=8192. Raising only the actor limit cannot remove this gate. Existing current-boot fullK6 AP/source plan remains held as shorter-learner evidence. |
| Small prompt binding | `e2b_offpolicy_parent_v4.py:33` | Private `context_source()` changes the generic exact-ceiling constructor from65536 to32768. Original tool episode uses summary mode, compaction threshold16384, output512, summary512; eight steps and seeds731731–731736 remain unchanged. Threshold16K is a compaction trigger, not a model ceiling. |
| Shared prompt manager | `benchmarks/resum_context.py:184,469` | Generic exact-lab constructor still demands65536. `query()` counts rendered IDs and sets `max_tokens=min(requested,context-count)` with safety0 in exact mode, but requires >=512 available output. It also permits emergency working-copy tool/user truncation to4000/1000/250 characters. |
| Shared runner | `benchmarks/run_one.py:214,236,320` | Defaults can request65536 output; non-managed retry subtracts256 and requires1024 available. Managed GRPO must use explicit32K context and original output caps, not inherit these defaults. |
| Large native actor | `grpo_workstation_lab/orchestration/single5090_native_policy_actor_parent_v1.py:44` | Already max_model_len32768, TP1/PP1, block16, prefill1024, original maxseq1, BF16 KV pool4,831,838,208 B. Native M2 successor changes maxseq only. Original first requests cap generation2048; those short requests do not qualify full32K M2 occupancy. |
| Large data/learner | `qat_recomputed_serial_update_v1.py:34,63,408`; `qatrecomputed_engineering_update_v27.py:43` | Base validator still exposes32768 or65536; engineering27 requires32768. All genuine segments must use32768 and reject overflow, not truncate action IDs or masks. Large K6 original seeds2026092900–2026092905 and current task#6 rich_3882 are distinct from smallK6. |
| Large historical capacity | `qat_bf16_context32k_backward_v12.py:30,94`; `qat_bf16_context32k_backward_v18.py` | Balanced16K+16K exists, but uses `activation_storage_context("cpu")`; current GPU-resident derivative route is separately unqualified. |

Unprefixed small files above are in `benchmarks/training_perf/research/`; large
files are in `grpo_workstation_lab/adapters/`. Exact absolute source hashes are
in the accompanying JSON. The old `action_parity_contract_v3.json` and natural
probe configs still describe32K+32K/65536: historical artifacts, not current
authority. Model positional maxima131072(E2B)/262144(31B) likewise do not override
the requested32K workload cap.

## Native KV memory, without a GPU run

For BF16 KV, bytes/token/layer = 2(K,V) × 2(dtype) × KV-heads × head-dimension.
`vllm/model_executor/models/gemma4.py:417,485` and the runner skip shared-cache
aliases. E2B therefore has15 allocations:12 local(head1,dim256,window512) and
3 full(head1,dim512), not35 allocations. 31B has60:50 local(head16,dim256,
window1024) and10 full(head4,dim512). Its `attention_k_eq_v` does not halve KV
storage. Native TP divides KV heads when possible; small one-head KV is replicated.

The executable source-only audit runs the installed integer cache-spec and
grouping methods with represented BF16 size2, no Torch import. Sliding admission
uses `ceil(min(window-1+in_flight,32768)/block)+1`, then actual source grouping.
In-flight is1024 for current large PP1/no-async and4096 for the small baseline.

| Layout per GPU | Steady logical M1 | Native grouped M1 bound | Native M2 bound |
|---|---:|---:|---:|
| E2B TP1, block32 assumption | 207,618,048 B | 258,342,912–258,736,128 B | 516,685,824–517,472,256 B |
| 31B TP1, block16 | 3,523,215,360 B | 4,375,183,360 B | 8,750,366,720 B |
| 31B TP2, block16, proposed | 1,761,607,680 B | 2,187,591,680 B | 4,375,183,360 B |

These are conditional source bounds, not observed pool/workspace fit. The actual
attention backend may customize/pad pages or choose another sliding block size.
Null blocks, pooled free blocks, graph/workspace/LoRA/model allocations and
concurrent requests need runtime witnesses. Hybrid-disabled small unpadded KV
would be603,979,776 B/request. The large current4.5GiB TP1 pool cannot fit two
full32K requests: full attention alone needs5GiB for M2. Do not shorten context
or silently preempt/serialize and label that an M2 full32K fit. K6 is the reward
group size, not a requirement for six simultaneous full-context sequences.

## Required actual runtime validation

For every ACTING and summary request, tokenize the exact submitted messages,
tool schema and template options on the native endpoint. Record full prompt IDs
or a retained exact-ID hash/count, requested output, granted output, policy epoch,
request ID, seeds and total ceiling. Central budget must grant
`min(requested_output,32768-len(actual_prompt_ids))`; when no generation room
remains, compact explicitly before submitting. Retain original512/2048 task
generation caps. A balanced capacity probe is separately labeled and cannot
change seeds, rewards or generation caps of the actual K6 task run.

Join native prefill IDs/count to the same rendered request. During decode require
generated count <= granted count and prompt+generated <=32768, counting reasoning
tokens even if hidden by the parser. Check terminal native/HTTP token-count and
selected-logprob/mask correspondence; prefix-cache hits do not reduce logical
context count. Check actual server max_model_len, KV dtype/group/alias/block
descriptors, allocated/free pages, preemptions and replay. Test exactly16K+16K,
one-token remaining, full-prompt exhaustion and over-limit rejection under a
separate root budget; no such GPU validation occurred here.

After every tool result, render and count again. Preserve the durable full
trajectory. Summary compaction records source span/hash, summary checkpoint,
summary request budget and accepted summary; do not silently trim action tokens.
Existing emergency `bounded_message` is working-prompt truncation: make any such
use explicit in the request ledger, or adopt root's explicit policy and qualify
that change. It can remove tool/user characters while leaving the full durable
trajectory intact; it is not evidence that every source character was retained
in the acting prompt. A training segment contains exact submitted prompt plus
actual generated IDs <=32768, with unchanged action masks/old-q and compaction
interval normalization. Never stitch tool turns into an unbounded learner segment.

## Concrete GPU-resident route and qualification

Small: keep actor on GPU0 and one learner initially on GPU2, with serial K6 and
current exact model/objective. Replace the8K admission only in a separately
reviewed32K successor; use activation recomputation and memory-efficient attention
before a balanced32K learner screen. A single BF16 hidden tensor at32K is96MiB;
a naive8-head FP32 full attention-score matrix is32GiB. Avoid materializing that
matrix. Measure allocated/reserved memory and external allocations while actor
remains resident, then original update/export/actor reload/Adam-RNG restore.
Do not extend the old64GiB/1200s authority or assume32K fits its deadline.

Large: first qualify full32K M1 on the current native TP1 actor, then a separately
reviewed TP2 actor can target M2 with ~4.375GB KV per GPU, plus model/graph reserve.
The existing TP2 peer tests are collective components, not an actual TP2 actor
qualification. Collect original K6 with bounded concurrency, then stop owned
actor processes and release their KV/graphs before a six-GPU0–5 resident learner
phase. GPU6 stays excluded. Preserve model/adapter provenance across that handoff;
fresh actor reload uses the actual exported adapter, and fresh learner restore
must preserve Adam/RNG/consumed-group state. Actor teardown/load/export time is
part of cycle performance. A runtime-native actor sleep/wake route is a later
alternative only if it proves weights/KV stay within GPU budgets without hidden
CPU swapping; this audit does not assume such a capability.

31B's one BF16 hidden tensor is336MiB; naive32-head FP32 full score matrix is128GiB.
Shard frozen represented weights/adapter optimizer state across GPUs0–5, recompute
activations, and use tiled/flash attention with qualified input/backward math.
The prepared native-forward resident weight-VJP operation is only a single
projection; it cannot yet replace the whole learner's CPU saved-tensor hooks.
Retain the current native packed-W4 forward and independently reconstructed BF16
effective weight for frozen-base VJP, with explicit GPU lifetime/no CPU transfers.

Retained `actual_factory25_fullmodel32768_backward_verified_v1.json` reports
six-rank balanced32K backward, roughly23.8GB peak allocated/rank, host peak
156,476,985,344 B (145.73GiB), maximum forward/backward567.77s and no optimizer
step. It explicitly leaves serving parity and matched-policy quality unqualified.
Reuse that as historical capacity evidence; it does not qualify the current
fast native GPU-resident route. Run cheap represented-operation screens first,
then bounded32K forward/backward and genuine full-cycle validation. No25% whole
cycle utilization/performance improvement or training-quality claim is earned.

Source/config arithmetic checks passed;841,383 bytes pinned. No weights,
framework, GPU, queue, AP, lease, service or existing pinned file was touched.
