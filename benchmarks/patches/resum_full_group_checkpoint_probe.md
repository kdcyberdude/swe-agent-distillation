# Opt-in 60-layer grouped checkpoint probe (proposal; unapplied)

`resum_group_checkpoint_candidate.install_group_checkpoint(policy.text_model)`
now covers all 60 Gemma 4 text layers as 15 contiguous groups of four. It keeps
each layer's existing non-reentrant checkpoint enabled. The supported forward
contract is the current text-only trainer: training mode, `use_cache=False`,
no per-layer inputs, and no shared KV layers. It passes the same token embeddings,
causal masks, position IDs, rotary embeddings, layer kwargs, final norm, and
`BaseModelOutputWithPast` as the trainer's Gemma forward. The helper is opt-in;
no live trainer imports it.

## Minimal integration to evaluate after the one-GPU gate

Add a `--group-checkpoint-four` flag **only to `probe`**. In
`_build_distributed`, after `gradient_checkpointing_enable(...)` and before
`init_fsdp2_policy(...)`, install the helper when that flag is set:

```python
if getattr(args, "group_checkpoint_four", False):
    from patches.resum_group_checkpoint_candidate import install_group_checkpoint
    install_group_checkpoint(policy.text_model)  # 0–59; all inner checkpoints stay on
```

The guard should require `rank == 32`, `alpha == 64`, 60 text layers, no
per-layer input, no shared KV, `use_cache=False`, and the unchanged BF16/Flex
probe setup. Emit `group_checkpoint_four` and the helper SHA256 in each result.
Do not expose this option to `train-step` until the distributed proof passes.

## Six-rank gate

1. Save a matched six-rank baseline at 8,192 tokens, with the existing
   `--memory-diagnostic`, fixed token seed, 256 selected tokens, LoRA seed,
   checkpoint, attention backend, and pinned CPU offload. Record per-rank saved
   bytes and tensor shapes, forward/backward allocated and reserved peaks,
   host-memory low watermark, time, loss, output checksum, and each LoRA A/B
   gradient checksum. All ranks must have adequate host reserve and at least
   1 GiB post-forward and post-backward GPU reserved headroom.
2. Run the candidate at 8,192 with the same inputs and diagnostics. Abort on
   nonfinite values, missing gradients, output or gradient parity failure,
   increased saved bytes, material allocated peak regression, collective
   mismatch/hang, or host/GPU headroom failure. Use a rank-coordinated
   exception/timeout path so one rank cannot strand peers in an FSDP collective.
   Enable PyTorch distributed detail logging and record per-rank collective
   traces; inspect layer all-gather and reduce-scatter sequence against the
   baseline. The one-GPU gate cannot establish this ordering.
3. Only then run the unchanged and candidate six-rank probe at an **actual**
   32,768-token sequence, using the same exact 32k input IDs and selected
   positions. Extend the diagnostic's current 8k-only guard to permit this
   explicit gated run, retaining host and GPU reserves and a watchdog timeout.
   Do not infer a 32k fit from 8k scaling. Report the measured 32k saved bytes,
   forward/backward peaks, host low watermark, time, parity, and collective
   order on every rank. A fit claim requires the candidate 32k pass itself.

The single-GPU gate's scalar surrogate loss and random tokens are synthetic.
The six-rank probe is also synthetic and cannot establish a successful RL
update. `group_only` (disabled inner checkpoints) remains a separately labeled
fallback experiment and must not be substituted silently for the nested form.
