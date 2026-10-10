# AutoMegaKernel relevance to large SFT

Reviewed 10 October 2026. Large SFT remains the only active recipe.

The [paper](https://arxiv.org/pdf/2606.09682) evaluates a persistent forward
kernel for batch-one, position-zero Llama decode. It does not establish a
training-backward or multi-GPU learner speedup. Its useful contribution here
is an explicit task dependency graph, static producer/join and buffer-order
checks, and a structured scheduling search. Those mechanisms could help
validate a future fused backward schedule; they do not prove numerical
accuracy or training quality.

The reported inference gains cannot be applied to our MFU timeline. Some
comparisons change weight precision, and the paper reports an equal-BF16 gap
against graph-replayed cuBLAS. Its cross-SM synchronization cost is a reason
to measure coarse fusion rather than assume one launch is always faster.
Gemma-specific attention, backward contractions, heterogeneous GPU placement
and PCIe collectives still need our own implementation and evidence.

[Current code](https://github.com/RightNow-AI/AutoMegaKernel/tree/884534c4d2dbed4381576f81a79ae97feca53c34)
was reviewed at commit `884534c4d2dbed4381576f81a79ae97feca53c34`.
The schedule validator and cooperative per-SM scheduler are present. Its
README is a separate revision from the paper; differing performance numbers
are not merged. No package installation, compilation, GPU execution or new
tensor/reference measurement was performed.

Use the dependency and lifetime checks when preparing the GPU-resident
training route. Keep direct-P2P transport, local autograd staging, useful
compute and peer readiness separate in the cost model. Prioritize the actual
backward critical path before adding a persistent scheduler.

Machine-readable source URLs, hashes, bounded reads and scope:
`sft31-current-AutoMegaKernel-paper-resume-20261010-primary-source-readout-v1.json`.
