# Four-layer checkpoint proof (deferred)

Keep the final-norm candidate independent of this experiment. The current
trainer enables a non-reentrant checkpoint on every decoder layer through
`GradientCheckpointingLayer.__call__`. A four-layer outer checkpoint must not
quietly turn those off.

1. In a diagnostic copy, wrap four contiguous real-checkpoint decoder layers
   with an outer `checkpoint(..., use_reentrant=False)`, leaving each inner
   layer's `gradient_checkpointing=True`. Assert all four flags before forward,
   instrument inner checkpoint invocations, and record saved-tensor shapes and
   bytes with the same whole-forward pinned-CPU hooks. The first slice should
   span layers 2–5, including one full-attention layer. Use the real positional
   embeddings, masks, and LoRA initialization; never shorten the 32k sequence
   for a claimed 32k fit result.
2. Compare outputs and each LoRA A/B gradient against the unchanged four-layer
   reference on the same token IDs, first at 1,056 tokens and then at 8,192.
   Record forward/backward GPU peaks, host saves, and elapsed time. Stop if
   nested checkpoint replay raises, changes gradients, increases either peak,
   or causes different FSDP collective order.
3. Only if the nested form fails to save memory, test a second **explicitly
   labeled** variant with the four inner layer checkpoints disabled inside the
   group. It may retain large within-group activations; it is not assumed to
   save host or GPU memory. Compare it with the same reference and abort gates.
4. Advance to six-rank full-model 8k only after the small proof passes. The
   theoretical 32k reduction from 60 to 15 BF16 boundaries is 88.6 GiB across
   six ranks; actual net savings remain unknown until all saved tensors and
   FSDP effects are counted. A guarded actual 32,768-token six-rank pass is
   required before any fit claim.

Do not substitute `gradient_checkpointing_enable(every_n_layers=4)` for this
proof: it checkpoints every fourth layer and retains ordinary activations in
the other layers, which tests a different memory tradeoff.
