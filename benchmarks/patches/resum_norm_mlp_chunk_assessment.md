# Frozen norm/MLP chunk candidate: rejected

The six-rank 32,768-token LoRA-chunk probe reached backward checkpoint replay,
then failed in two full-sequence temporaries. On 4090 ranks 2–4, Gemma 4
`q_norm` tried to allocate a 2.00 GiB FP32 `hidden_states.pow(2)` tensor with
1.25–1.27 GiB free. On 5090 ranks 0, 1, and 5, text MLP gate/up projection
tried to allocate a 1.31 GiB BF16 intermediate with about 1.0–1.15 GiB free.
The original forward had offloaded 21.003 GiB of saved tensors per rank; the
per-layer checkpoint replay executes during backward outside those forward
offload hooks. Source: `full32k_chunked_unpinned_trim_v1.log`.

An isolated helper chunks frozen `layers.{0,1}.self_attn.q_norm` and
`layers.{0,1}.mlp` on the real checkpoint's sliding layer 0 and full layer 5.
LoRA delta remains FP32-chunked. The two-layer gate used BF16, rank 32,
alpha 64, 1,024-token norm/MLP chunks, GPU 3 only, a 75% process cap,
`timeout 300s`, and a 32 GiB host reserve. State dict keys were unchanged;
two CPU tests passed. The prespecified gate required **relative L2 ≤ 0.005
for every captured output and gradient**. Both GPU lengths failed it.

| Tokens | Final output rel L2 / cosine | Worst direct norm/MLP output rel L2 | Worst direct input grad rel L2 / cosine | Worst LoRA A/B grad rel L2 | Peak allocated reference → candidate | Peak reserved reference → candidate |
|---:|---:|---:|---:|---:|---:|---:|
| 1,056 | 0.004427 / 0.999990 | 0.006900 (layer 1 MLP) | 0.011517 / 0.999934 (layer 1 q norm) | 0.003393 | 5.135 → 5.264 GiB | 5.520 → 5.596 GiB |
| 8,192 | 0 / ~1 | 0 | 0.005455 / 0.999985 (layer 0 MLP) | 0.000656 | 9.144 → 10.172 GiB | 11.258 → 11.320 GiB |

The 8,192-token total allocated peak rose by 1.028 GiB. Equal saved
CUDA tensor bytes in both variants (0.0635 GiB at 1,056; 0.4923 GiB at 8,192)
do not offset that increase. The full 60-layer numerical drift and 32k memory
effect remain unmeasured. This candidate must not be integrated as a recovery.

A recompute-only variant was also rejected. Switching from ordinary norm/MLP
operations in the first forward to chunked operations only in non-reentrant
checkpoint replay raised `torch.utils.checkpoint.CheckpointError`: 64 tensors
saved in the original forward versus 55 in recomputation. A 2,048-token
exploration had exact 1,056-token parity (one chunk), but the 8,192-token
direct input gradient still exceeded the gate (0.005485 relative L2).

## Pinned artifacts

- Six-rank 32k failure log `full32k_chunked_unpinned_trim_v1.log` SHA256:
  `155ef4491aa5e380f52435c77a1a2e977f94bb120c2746f8771b39f6e4c077d7`
- Real-weight checkpoint index SHA256:
  `d4aff3b976d69c123a29d1c085d7ba4de1ac3f4ca1726a7f81e1b11462a64ea2`
- Final helper `resum_norm_mlp_chunk_candidate.py` SHA256:
  `fd57ccf8929410199bd99e6d73cafab3eb117c8a3c35abf88f97ceb3afe2b6a1`
- Gate `resum_norm_mlp_chunk_gate.py` SHA256:
  `8ae7a1d7c5ae12ffc3bb6a74b2d457eae5f149c2d0f5b82c6a0a73b20e5cda34`
- 1,056 final log `resum_norm_mlp_chunk_1056_final.log` SHA256:
  `fd27052570f28ab538b163ed20e7c289387940ddf80f55aeda83c659cb03efd2`
- 8,192 final log `resum_norm_mlp_chunk_8192_final.log` SHA256:
  `a1955711635d50238c939379df7d9ff6c15f64a2c6100740340d526c35200fc5`
- Recompute-only failure log `resum_norm_mlp_recompute_1056.log` SHA256:
  `d21e694a07c661b551831dcee23f44d4a5e8eebf39315eb21e0ee8189b013f63`
