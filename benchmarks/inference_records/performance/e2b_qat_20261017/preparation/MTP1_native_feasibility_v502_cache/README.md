# Native one-draft feasibility before model qualification

The pinned Gemma4 proposer hash remains9991210d7babd2caf2cd10797ca8688543dedeafbc3b86bc7c979c1a6ae9f949. It inherits AutoRegressiveSpeculator, whose pinned source contains explicit one-step paths at lines102,181,332 and loops for remaining drafts beginning at1. The GPU-hidden stdlib inspection archives both exact native source files; it imports no Torch or CUDA.

The [official Gemma4 MTP documentation](https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/#gemma-4-assistant-models) gives an E2B assistant example with one draft. That8K example and source branches do not prove compatibility, performance or quality at our32K ceiling.

The clean two-draft control accepts its second position on67.17%of attempts. Under the explicitly conditional one-bonus-token proxy, one draft needs over27.21%less round time to improve generation. Native target batching, assistant cost, scheduling and stopping can differ; no speed forecast follows.

Next qualification should use separate strict one-draft scheduler/runtime guards while leaving the current two/four-draft sources untouched. Reuse unchanged native proposal/standard verification, QAT/BF16 target, BF16 assistant, M32/local2D/q5 helpers, exact original five controls and frozen input/checkpoint hashes. Run native/M32 phases with ten responses per card, actual runtime and cache/committed-position reconciliation, and emitted-ID/stop checks on GPU0andGPU2. Preserve every failure. Use the original4CPU/24GiBqueue/22GiBDocker/420s bounds per diagnostic and respect live leases. No six-GPU serving job, quality promotion or model probe is admitted by this source inspection.

[Exact source/AST evidence and cost decision](source_feasibility.json).

A separate strict one-draft scheduler is now derived with an exact source inverse. All14targeted CPU controls pass, including accepted0/1cache work, async/EOS positions and rejection of other modes. The original two/four-draft source is unchanged. Actual native1 runtime normalization, pinned-image import, paired model witness and serving admission remain unimplemented and unqualified.
