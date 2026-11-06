# E4B public-trajectory distillation diagnostics

See the [research and implementation report](../../../../docs/optimize/e4b-distillation-research.md) and `final-summary.json`. These records do **not** contain a new task-accuracy measurement or a quality-qualified adapter.

`corpus/report.json` pins teacher identity, public shard bytes and admission outcomes. `windows/report.json` is the superseded initial serialization; `windows-v2/report.json` is the corrected `adk-native-prefix-v2` corpus. The trained student uses the original E4B CT checkpoint dequantized to a frozen BF16 training base, with rank32 Q/V LoRA. Dataset files, weights and caches remain on `/alex/gemma_swe_artifacts/e4b_distillation_20261106`.

Passed: 47 relevant CPU regressions, initial/corrected short training, corrected4K tool-continuation training, and official-wrapper CT/LoRA loading with two task-free model requests. Retained limitations/failures: the initial continuation-prefix mismatch, original32K-training OOM, an unpromoted saved-tensor CPU-placement comparison and a fixture-selector failure before GPU launch. The corrected trainer rejects the older data serialization.

`serve-probe/report.json` preserves actual model requests/responses. `launches/` preserves source/resource commands, raw logs and telemetry for all GPU attempts. Whole-launch power includes initialization, validation and idle time; it is not sustained MFU or inference-throughput evidence. Original `summary.json` and `checksums.json` remain unchanged; `final-summary.json` and `final-checksums.json` add later diagnostics. Raw logs/CSV retain original bytes.

`review-recovery.json` records eight completed native first-pass review lenses and the applied prefix finding. A workstation restart cleared temporary review state before the final receipt. **Code review: skipped (ce-code-review unavailable)**; the final manual scan and47-test verification are recorded. The external Claude review was rejected by automatic approval before any external job started.
