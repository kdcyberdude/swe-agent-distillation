# Original Qwen FP8 Task128 CPU handoff

Both explicit SM89 and SM120 object builds passed for M5 K128 and M5 full K17408. Four standard-library semantic/mapping checks passed after final filenames. Compilation initialized no CUDA runtime and imported no Torch. See compile_v1.json for commands, exact retained native PTX/source hashes and objects.

The body preserves original E4M3 bytes and FP32 block128 scales, K32 FP8 MMA/FP32 dot, the retained native PTX activation-scale multiply followed by weight-scale FMA, and BF16 output rounding. This is one N64 full-K projection tile, not a full projection runtime or persistent model decoder. Task128 is reserved but unregistered. Original activation quantization is still native. No numerical GPU result or speed claim exists.

Next CPU request: one trusted retained shard11 layer0 down-projection M5 capture, weights_only=True/map_location=cpu/mmap and CUDA tripwire, core31/thread1/aggregate RSS1GiB/30s. Export original A/activation-scale plus original checkpoint safetensors byte ranges for N64 K128 and N64 fullK17408, with original weight-scale row. No full model or full checkpoint hash scan. Hash full small retained capture, source header, input file identity and exported ranges/blobs. This request is not an admission.

Only after actual input binding, native control and Task128 registration are reviewable should a bounded GPU screen be proposed. Preserve all existing numerical and quality gates, original FP8/FP32 recurrent state/BF16 KV, xhigh and trained MTP4.

Primary integration delta: Task126 header inclusion is guarded by MPK_GEMMA31B_ORIGINAL_QAT_TILE, enabled only for QAT graphs; sealed QAT sources remain unchanged.
