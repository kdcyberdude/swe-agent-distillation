# Two-layer grouped checkpoint candidate: one-GPU 8k gate

The full six-rank four-layer 8k diagnostic completed backward on 4090 ranks
2–4, then failed their 1 GiB reserved-memory headroom guard. Its
original log remains at `benchmarks/results/resum/training_probe/full8k_group_memory_v1.log`.
This follow-up changes only the isolated candidate and gate in this directory.

The gate loaded real Gemma 4 31B checkpoint layers 2–5, used rank-32/alpha-64
LoRA on Q/V, BF16 FlexAttention, CPU saved-tensor offload, one 8192-token
synthetic input, and a squared-hidden-state loss. Each process exposed only
physical GPU3, capped PyTorch allocations at 75% of that GPU, and had a 240 s
timeout. The two-layer nested gate also passed at 1056 tokens first.

| 8192-token mode | CPU saved tensors | Reduction vs reference | Peak allocated GPU, forward / total | Peak reserved GPU, total | Output / every LoRA A/B gradient |
| --- | ---: | ---: | ---: | ---: | --- |
| Per-layer reference | 704,730,112 B | — | 8.339 / 11.893 GiB | 12.490 GiB | reference |
| Two-layer nested | 528,569,344 B | 176,160,768 B (25.0%) | 8.778 / 12.136 GiB | 12.588 GiB | exact match |
| Four-layer nested | 440,488,960 B | 264,241,152 B (37.5%) | 8.696 / 12.136 GiB | 12.666 GiB | exact match |
| Two-layer group only | 528,569,344 B | 176,160,768 B (25.0%) | 8.778 / 17.050 GiB | 17.615 GiB | exact match; GPU peak gate failed |

The two-layer nested gate invoked all four inner checkpoints and two outer
groups in forward and replay (8 inner and 4 outer calls total). The group-only
gate invoked no inner checkpoint. Local output and all 16 LoRA gradients had
zero maximum absolute error and zero relative L2 error for each variant.
The CPU savings come from fewer BF16 hidden-state boundaries; the remaining
FP32 final norm save is common to all variants.

Keep inner per-layer checkpoints. Two-layer grouping trades half of the local
CPU saving from four-layer grouping for essentially the same local backward
GPU peak. Group-only raises the local peak by 5.157 GiB and fails the bounded
gate. None of these one-GPU results proves FSDP collective order, six-rank
headroom, or 32k fit. Given the completed six-rank four-layer failure, the
two-layer candidate is not justified for another full run on this evidence.

Logs: `benchmarks/results/resum/training_probe/group2_nested_1056.log`,
`group2_nested_8192.log`, `group4_nested_8192_v2.log`, and
`group2_only_8192.log`. The latter has a nonzero exit after emitting metrics,
because the allocated GPU peak exceeded the gate's tolerance.

## Full six-rank failure and FSDP interpretation

The original six-rank group-four log has no successful `infrastructure_probe`
record. It does show 4090 ranks 2–4 raising `8k backward left under 1 GiB
reserved-memory GPU headroom`, after allocator warnings where a 20 MiB mapping
found only 1.875–19.875 MiB free. This is a deliberate guard failure after
`loss.backward()` and `torch.cuda.synchronize()` returned on those ranks; it is
not evidence that the backward computation itself threw an OOM. The other
ranks were then terminated by torchrun. The failed run did not emit actual
per-rank allocated/reserved peaks before that guard, so the exact excess is
unknown.

The trainer calls `fully_shard` on every decoder layer and then on the policy.
Its group wrapper is installed before those calls and leaves each inner
non-reentrant layer checkpoint active. During backward, an outer group replay
therefore reruns several individually sharded layer forwards while the inner
checkpoints and FSDP hooks also rerun or unshard layer work. No explicit FSDP
prefetch tuning is present in the trainer. Overlap among recompute activations,
unsharded parameters, and allocator reservations is a plausible cause of the
six-rank peak, but the failed log cannot isolate it. The one-GPU gate lacks
FSDP and its equal 12.136 GiB nested group-two/four peaks cannot predict the
distributed overlap.

One bounded next probe, if distributed diagnosis is needed: use only physical
4090 GPUs 3 and 6 for a two-rank FSDP2 four-real-layer 8k diagnostic. Compare
the unchanged per-layer reference with nested groups of two and four in
separate processes, fixed IDs/LoRA seed, 75% per-process allocation cap,
240 s timeout, and 32 GiB minimum host reserve. Immediately before each
forward and backward headroom guard, emit each rank's *current and peak*
`memory_allocated` and `memory_reserved`, device capacity, and computed
reserved headroom; also emit stage markers around each layer's FSDP forward
and backward to locate the overlap. Stop if parity, host reserve, or 1 GiB
reserved headroom fails. This could distinguish allocator reservation from
live tensor growth under FSDP2, but still would not prove a 60-layer six-rank
fit.

## Bounded two-rank FSDP2 follow-up

An isolated four-real-layer FSDP2 gate then used only physical 4090 GPUs 2,3,
the same 8192 IDs, 32 GiB host guard, and a 240 s timeout. The first 75%
per-process-cap attempt stopped after nested-two backward: its 17.369 GiB
reserved peak left only 0.270 GiB under that cap. Its log remains at
`benchmarks/results/resum/training_probe/group_fsdp2_two_rank_8192.log`.
The second attempt used an 85% cap (19.991 GiB) and completed all variants.
Each rank reported the same memory values:

| Mode | CPU saved tensors/rank | Backward peak allocated | Backward peak reserved | Physical reserved headroom | Cap headroom |
| --- | ---: | ---: | ---: | ---: | ---: |
| Per-layer reference | 704,730,112 B | 13.151 GiB | 16.371 GiB | 7.147 GiB | 3.620 GiB |
| Nested two | 528,569,344 B | 13.397 GiB | 17.643 GiB | 5.876 GiB | 2.348 GiB |
| Nested four | 440,488,960 B | 14.661 GiB | 18.775 GiB | 4.743 GiB | 1.215 GiB |

On both ranks, outputs and all 16 rank-local Q/V LoRA A/B gradient shards
matched the reference exactly (zero maximum absolute and relative L2 error).
The six-rank peak failure is consistent with the additional FSDP2 backward
memory observed here: nested four added 1.510 GiB allocated and 2.404 GiB
reserved versus the local reference; nested two added 0.246 and 1.271 GiB.
These are four-layer measurements, with sequential variants sharing an
allocator cache; they do not establish what the full 60-layer peak would be.

The successful log and per-rank SHA manifests are in
`benchmarks/results/resum/training_probe/group_fsdp2_two_rank_8192_cap85.log`.
The diagnostic implementation is `resum_group_fsdp2_gate.py`. It did not
modify the live trainer or use a 5090.
