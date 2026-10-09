# One-gate retained header join review

**Native X/Y keys in V1 do not exist. Two norm-output keys provide proven X aliases; native Y payload was never retained, so a plan-field-only repair is insufficient.**

Actual closed V1 passed the real410-native/220-LoRA meta factory and tied-head checks, then failed looking up native X before any control forward. This is a retained-input lookup failure, with no numerical, performance or successful-cleanup result.

The exact X aliases are `norm.layers.4.pre_feedforward_layernorm.call0.Y` in rank2 full1024 and `norm.layers.4.pre_feedforward_layernorm.call1.Y` in rank0 tail13. Their headers are BF16 with the exact expected shapes. Original norm chunks/concatenation, immediate decoder norm→MLP call and matching1024-token MLP split/gate call preserve these values. Full module norm-output SHA equals recorded native-X SHA. Tail primitive normY has no separate recorded digest; the runtime recorded-native-X hash gate remains necessary.

Original capture retains X/Y arrays only for norms. Native records retain X/Y hashes, and native arrays contain only gO/gI. Activated gate multiply input, up output and multiply result are different tensors and cannot replace raw gate Y. A new worker must state that native Y is a hashed witness, use original control Marlin output for strict paired Y regression, preserve all gI/finite/cleanup gates and claim no absolute-Y accuracy from a digest.

Native gO/gI and existing fixture headers match BF16 shape and byte counts. Headers alone do not prove the extracted fixture bytes equal those source tensors; retain existing derivation evidence or perform a selected runtime equality join. Live X element stride/storage offset remains distinct from Safetensors data byte offsets.

Only three declared headers were read; no tensor bytes, framework or GPU work, full-array hashing or frozen-source edits occurred. Exact keys, offsets, header pins, call-source pins and V1 receipts are in the companion JSON. Root owns any V2 admission and dispatch.
