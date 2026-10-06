# Capacity5 backward memory: focused independent second look

**Decision:** approve the exact block-backward5 source for **one synthetic full-model 32768-token capacity diagnostic**, first-order gradients only.

**Marker:** `APPROVED_BLOCK_BACKWARD_V5_CAPACITY_DIAGNOSTIC`.

The unchanged primitive numerical gate remains **failed**. This decision does not qualify actor parity, genuine K6 rewards, optimizer/update/export/resume or full-model backward. Existing source/model/original-owner/resource/admission/cleanup gates remain required; the report grants no GPU or lease execution authority.

## OOM diagnosis

Capacity4's rank2 trace identifies a **672 MiB** FP32 post-attention RMSNorm multiplication during checkpoint recomputation: `[1,32768,5376]`. Factory5 preserves the original norm math and weights while recomputing1024-token blocks. Exact CPU output/input-gradient and nested-checkpoint controls pass.

Capacity5 completed the exact **16384 prompt +16384 action** forward and finite loss on all six ranks. Allocator warnings show **1 GiB** followed by **512 MiB**. Saved rank2/3/4 failures end in the C++ autograd engine and do not identify its allocating operator.

The strongest supported cause family is large gradient buffers outside the query-tile bound. Actual CPU hooks on the prior graph produce dense whole-Q `SliceBackward0` gradients; the real BF16 full-Q shape is1GiB. Installed efficient-SDPA backward geometry returns dense repeated eight-head FP32 K/V gradients of512MiB each. Sizes cannot uniquely distinguish these from other equal-sized workspaces. One-KV repetition can be a zero-head-stride view, so its logical size does not prove forward materialization. CPU saved-tensor offload does not bound these temporary backward buffers.

The earlier FULLATTENTION32K_GPU5 failure was separately proven to be a48GiB host cgroup OOM.

## Source and CPU review

Custom backward5 delegates unchanged validated attention4 forward. Backward recomputes detached query/head blocks as leaves, writes disjoint Q blocks directly, accumulates overlapping unrepeated K/V gradients in FP32 and casts once. Global/sliding offsets, head mapping, partial groups/tails, incoming gradient layout and first-order upstream routing are consistent. `once_differentiable` excludes second-order support.

Eight independent CPU cases cover noncontiguous inputs, five query tiles, partial tails, global/sliding attention, partial head groups, shared K/V and outer checkpoint. Forward is exact throughout; BF16 gradients are exact. The sole FP32 alias residual is4.768e-7 within the existing CPU tolerance. CUDA was hidden and uninitialized. An initial reviewer clone omitted function defaults; its failure and corrected run are preserved in JSON.

The change removes repeated whole-Q view-scatter graphs. One full Q destination and dense native block gradients still exist; actual whole-model/FSDP memory fit remains unproved.

## Actual GPU evidence

GPU7 shows reference self-repeat Q maxima of **0.00048828125** on all six GPUs. Candidate rank2 reaches **0.0009765625**, exceeding that observed reference-repeat maximum. Variation is demonstrated; full residual equivalence is not.

GPU8 completes all six original/candidate pairs with full32768Q/K/V,32Q/4KV/head512 and outer checkpoint. Output/K/V are exact. Q maxima are **0.00048828125** throughout, failing the unchanged **3e-4 maximum** gate. Means are1.34e-9 to1.80e-9;81576–104103 of536870912 values change.

Selected ten largest signed discrepancies per rank are adjacent BF16 encodings. Global raw signed-int16 distances cross signs near zero and are **not valid ULP distances**. These examples do not prove all discrepancies are one ULP or fully explained by reference variation.

Paired peak allocation falls from8845950976 to7877001216bytes: **968949760bytes (0.9024GiB)** saved, with identical initial and forward peaks. This is isolated attention evidence. Six raw results, original owner and saved terminal cleanup are SHA256-bound in JSON.

## One next action

Run one exact full32768 synthetic capacity diagnostic with these custom-backward bytes. Capture forward/finite loss, actual backward, finite trainable Q/V LoRA gradients, frozen base and memory/phase receipts; no optimizer. Preserve any failure and keep primitive/actor gates unchanged.

Adapter5 SHA: `373e6ff384d177c668659b2d7b805853034896ff948f75a3fb2027b46163e306`.

Test5 SHA: `e3f04c94d94076274b5897a60ba26b652ed90aecb90dc181060e7eb2631ef31a`.

GPU8 archives exact adapter/probe bytes; its manifest pins live test5, which is absent from the small code snapshot. This focused decision approves no future launcher/package.
