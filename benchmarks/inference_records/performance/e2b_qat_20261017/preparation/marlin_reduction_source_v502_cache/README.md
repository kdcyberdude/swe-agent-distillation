# Pinned native reduction defaults

A capability-free/read-only/no-network128MiB CPU container reads four source
files from the exact native image, without importing Torch or accessing GPUs.
The native environment leaves the Marlin atomic flag unset. Its `envs.py`
defaults that flag to0; `marlin_utils.py` returns false before device-dependent
selection when it is disabled. `USE_FP32_REDUCE_DEFAULT` is true and the actual
linear class forwards the default. The retained serving Docker command passes
an explicit environment whitelist with no atomic override.

AST-only execution of the captured selector passes240default-disabled cases
and two enabled-flag architecture controls. These stubbed CPU cases test the
source branch, not actual GPU dispatch. The `native_function_sha256` field in
the readout fingerprints the annotation-free tested AST; original file hashes
are separately retained in `source_manifest.json`.

This agrees with the public [vLLM environment reference](https://docs.vllm.ai/en/v0.29.0/configuration/env_vars/),
but the exact pinned-image source governs this conclusion. No historical
per-kernel runtime flag was captured. Disabling an already-default-disabled
atomic path is not a supported next experiment; this does not locate native
logit variation, prove identical KV bytes, or qualify model quality/performance.
No serving flag, arithmetic or quality tolerance changes.
