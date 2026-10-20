# Nested-head MTP1 diagnostic outcome

Six CPU configuration controls reproduce loss of the outer head override when
native vLLM creates the nested Gemma4 language-model config. Setting both outer
and text_config head_dtype to float32 preserves the intended target setting.
Native dictionary overrides stay excluded from the BF16 draft. Seven observer
and exact-source-inverse CPU controls pass.

Both GPU diagnostics complete initialization and directly observe the target
processor configured as FP32 and its separate draft processor as BF16. Both
then exit1 at the observer assertion that the head weight and token-embedding
weight must be the identical Python object. No native/M32 sampling phase or
actual target forward tensor is observed. The joint witness remains failed;
no full-model, quality, precision deployment or MFU qualification follows.

The independent CPU closure exits0, retains both failures and reports the
joint witness false. The next observer must measure actual weight dtype,
storage metadata and exact canonical BF16 checkpoint bytes. Separate native
weight objects alone do not establish changed values. Do not change model
weights or native arithmetic, lower a quality floor, or claim that head
precision caused the earlier GSM8K regression. Preserve the original failure.
