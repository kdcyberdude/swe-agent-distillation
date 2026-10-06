# Updated-policy capture patch (unapplied)

`patches/resum_adapter_capture.patch` is based on the runner after the opt-in
tool timeout change and the trainer's live adapter-manifest helper. It has
**not** been applied to the active inference code. It contains no trainer edits.
Apply it only after that campaign and the BF16 32k backward/adapter-serving
gates have passed.

The patch adds explicit runner flags: `--served-model-alias` selects the LoRA
policy, `--summary-model-alias gemma-4-31b-it` keeps summaries on the frozen
BF16 base, and `--policy-version update-1 --policy-checkpoint <adapter SHA256>`
records the policy that generated each token. `--model gemma-4-31b-it` remains
the task/grading base. Agent and summary `/tokenize` calls use their respective
aliases. Existing base runs keep the same defaults.

The selected training configuration is now rank 32, alpha 64. When starting
`serve_model.py` with the exported adapter, pass `--max-lora-rank 32`; its
generic serving default remains 16. The active inference comparison uses
the base model and does not load a LoRA adapter.

The patched collector checks the server configuration for the BF16 base, both
served aliases, `--enable-lora`, and `--lora-modules ALIAS=ADAPTER_DIR`. It
checks `ADAPTER_DIR/adapter_manifest.json`: `--checkpoint-id` is the trainer's
SHA256 over sorted tensor names and raw tensor bytes, matching
`training_state.json.adapter_sha256`. The manifest also records the separate
SHA256 of `adapter_model.safetensors`; the collector verifies those file bytes,
and trainer resume verifies both hashes before loading. It then collects the
four remaining training-smoke tasks,
four seeds each, with a 300-second shell command timeout. The existing trainer
converter verifies exact prompt/completion token IDs, log probabilities,
grader rewards, and one checkpoint per update. No provenance is relabeled
after collection.

Patch application and test command, **after the campaign finishes**:

```sh
git apply --check benchmarks/patches/resum_adapter_capture.patch
git apply benchmarks/patches/resum_adapter_capture.patch
uv run --no-project --with pytest pytest -q benchmarks/tests/test_resum_context.py benchmarks/tests/test_resum_collect.py benchmarks/tests/test_resum_adapter.py
```

The patch was applied and tested in a temporary copied tree: 18 tests passed.
Actual LoRA serving and updated-policy collection remain untested until the GPU
feasibility gates pass.
