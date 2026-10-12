# Native early capture v1: HOLD

The capture follows the installed native Gemma4/SDPA interfaces, and its exact source edits restore the complete original native, worker and controller bodies. No framework, model, GPU, admission, token-input or tensor-payload evaluation was performed.

One worker-bound issue prevents admission: the callbacks catch `BaseException`, and `Capture.error` does not rethrow the `TimeoutError` raised by the one-shot 100-second alarm. An alarm arriving inside a capture callback can therefore disappear. The 110-second controller and 120-second queue bounds remain, but the advertised worker limit is not established. The root accepted this finding and assigned a private v2 interruption-escape change; v1 remains retained.

The actual installed SDPA returns BTHD output, matching the output/hook archive axis. The actual Gemma4 text attention and sliding-mask producer signatures match the pass-through wrappers, as does the seven-field mask preprocessing return. Registry-local restoration matches the installed interface implementation. The native backward and all100 finite-gradient checks precede the inserted all-rank stop; clipping, Adam and reset copies do not execute. The incoming hook returns `None`, preserving the original gradient.

Source checks confirm the default-off packet, all0–5 identity and seven lease-check routes, the512MiB operand/1MiB mask/256KiB anchor caps,544MiB owned-output limit, and8GiB disk floor. Their fresh live admission belongs to the root. The mask-row output check is sampled; it is not an instantaneous filesystem quota.

Actual mask equivalence, captured incoming gradients, all-rank clean closure and timing remain unknown until retained runtime evidence exists. This is a zero-update operand diagnostic and earns no numerical, training-quality, performance or MFU qualification.

The companion JSON pins the reviewed files and records the individual checks, original limits and exact next actions. Review v2 before issuing any authority.
