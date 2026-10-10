# Full packed-weight residency: held feasibility check

The combined learner now has a closed original-six allocator peak. Replacing its rank-local packed shard with the full frozen linear store may remove raw-weight all-gathers. These sums are planning evidence; they do not establish memory fit, a speedup or a hardware limit.

| Rank | Measured reserved GiB | Cap GiB | Margin keeping slots GiB | Margin omitting slots GiB |
|---|---:|---:|---:|---:|
| 0 | 8.277 | 29.000 | 7.937 | 8.497 |
| 1 | 8.592 | 29.000 | 7.623 | 8.182 |
| 2 | 8.324 | 21.000 | -0.110 | 0.450 |
| 3 | 8.508 | 21.000 | -0.293 | 0.266 |
| 4 | 8.457 | 21.000 | -0.242 | 0.317 |
| 5 | 8.695 | 29.000 | 7.519 | 8.079 |

The full packed linear store is16,473,784,320 bytes. Each current shard is2,745,630,720 bytes, with up to600,735,744 bytes in its two raw slots. Head, embeddings, LoRA, FSDP buffers and attention/activation memory already contribute to the measured peak; the calculation assumes their lifetimes stay the same. That assumption needs an actual fit test.

Use an owned full-store route with no redundant raw slots and retain every native view/gradient contract. Load the checkpoint once during setup; productive model data remains on GPUs. Gradient synchronization remains necessary. A six-rank bounded genuine-update test must cover maximum original shapes, finite gradients/Adam, source identity, cleanup, CUDA/allocator peaks and complete-update timing before a sustained test. Setup cost belongs in whole-job evidence.

Full residency competes for VRAM with the11.333GB gate/up replay cache; these are alternative storage budgets. Do not add the proposed savings or assume both fit. Evaluate their complete-update benefit against the same current configuration.

Retained evidence: [sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-actual-runtime-closure-v5.json](sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-actual-runtime-closure-v5.json). Machine-readable planning values: [large-SFT-full-packed-weight-residency-feasibility-20261010-v1.json](large-SFT-full-packed-weight-residency-feasibility-20261010-v1.json).
