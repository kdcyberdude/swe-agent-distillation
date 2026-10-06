# NATURAL1 resident class guard: CPU diagnosis

## Observed failure

`experiments/VLLM30V2NATURAL1/unit.log`, lines 65–125, shows all three PP
workers reached `after_model_load` after the safetensors load and LoRA manager
setup, then raised the same `ValueError: resident model or quantization class
differs` from `adapters/vllm30_v2_resident_identity_v1.py:139`. No resident
receipt was written. This does not establish that any worker completed model
startup, memory profiling, a natural request, or resident-weight parity.
The log separately reports compressed-tensors quantization, a
`CompressedTensorsWNA16` Marlin kernel on each PP worker, and
`Gemma4ForConditionalGeneration` in LoRA manager messages. The compound guard
short-circuits, so the error by itself identifies neither the quant-config
condition nor later tensor conditions.

## Exact class path from pinned local sources

The checkpoint `config.json` has
`architectures=["Gemma4ForConditionalGeneration"]`, `model_type=gemma4`,
and `quantization_config.format=pack-quantized`. The installed vLLM 0.30
registry maps that architecture to
`vllm.model_executor.models.gemma4_mm.Gemma4ForConditionalGeneration`
(`model_executor/models/registry.py:419`). Its constructor creates
`self.language_model` as `Gemma4ForCausalLM` via
`init_vllm_registered_model(... architectures=["Gemma4ForCausalLM"])`
(`gemma4_mm.py:1152–1158`). The causal LM constructor creates
`self.model = Gemma4Model` (`gemma4.py:1567–1580`). Thus the selected
text-layer traversal is:

```text
runner.model                         Gemma4ForConditionalGeneration (gemma4_mm.py)
runner.model.language_model          Gemma4ForCausalLM (gemma4.py)
runner.model.language_model.model    Gemma4Model (gemma4.py)
```

The staged V2 runner calls `load_lora_model` and **then** `after_model_load`
(`vllm30_v2_capture_staged_v2/vllm/v1/worker/gpu/model_runner.py:400–410`).
The installed LoRA manager stores the passed model as `self.model` and returns
that same model object (`lora/model_manager.py:94`,
`lora/worker_manager.py:86–106`); it wraps target modules, not the top-level
class. Its observed message names the top-level class
`Gemma4ForConditionalGeneration` (`unit.log:61–64`, emitted from
`lora/model_manager.py:211`). Therefore the first V1 guard operand expecting
`vllm.model_executor.models.gemma4.Gemma4ForCausalLM` for `runner.model`
is wrong for this launch. Because `or` short-circuits, V1 never evaluates
`model.model` on the actual wrapper. That next access would also be wrong:
the multimodal wrapper exposes `language_model`, not a direct `model`.

The installed `CompressedTensorsConfig` type resolves to
`vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors.CompressedTensorsConfig`;
its `get_name()` returns `compressed-tensors` (`compressed_tensors.py:83,120`).
The live log supports compressed-tensors selection, but the compound guard
does **not** provide a direct runtime class receipt for `cfg.quant_config`.
The quant class should remain an independent fail-closed check in a repaired
witness, with its observed actual class recorded if it fails.

CPU confirmation, without weights or GPU: importing the four installed
classes and constructing uninitialized `torch.nn.Module` shells yielded the
three exact class paths above and `outer_has_model False`. Command shape:

```sh
benchmarks/.venv/bin/python - <<'PY'
import torch
from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM, Gemma4Model
outer = Gemma4ForConditionalGeneration.__new__(Gemma4ForConditionalGeneration); torch.nn.Module.__init__(outer)
lm = Gemma4ForCausalLM.__new__(Gemma4ForCausalLM); torch.nn.Module.__init__(lm)
text = Gemma4Model.__new__(Gemma4Model); torch.nn.Module.__init__(text)
outer.language_model = lm; lm.model = text
for obj in (outer, outer.language_model, outer.language_model.model):
    print(type(obj).__module__ + '.' + type(obj).__name__)
print('outer_has_model', hasattr(outer, 'model'))
PY
```

This fixture proves the installed class/module layout and the V1 top-level
mismatch; it does not instantiate or inspect the live resident model.

## Minimal versioned repair proposal

Keep NATURAL1 sources and artifacts frozen. In a new `resident_identity_v2`
helper, select the multimodal wrapper **explicitly** and fail closed on any
other class:

```python
model = runner.model
require_class(model, "vllm.model_executor.models.gemma4_mm.Gemma4ForConditionalGeneration")
language_model = model.language_model
require_class(language_model, "vllm.model_executor.models.gemma4.Gemma4ForCausalLM")
text_model = language_model.model
require_class(text_model, "vllm.model_executor.models.gemma4.Gemma4Model")
require_class(cfg.quant_config, "...CompressedTensorsConfig")
```

Use `text_model.start_layer/end_layer/layers` and its selected norm and
projection tensors for the existing PP, frozen-base, W4A16, and checkpoint
byte comparisons. The source `model.language_model.layers.<n>.*` maps to
resident `language_model.model.layers.<n>.*` under the installed
`gemma4_mm.py` weight mapper (`gemma4_mm.py:1067–1073`); update recorded
`resident_name` accordingly. Add an installed `gemma4_mm.py` SHA pin
`ee77a4f9884524e35219e8230a65f73eef675f2a23540cb267a25bf7029ea9b7`.
Record separately named observed classes before each guard so a later failure
is attributable; never replace the check with a generic `hasattr` fallback.
Version the hook, staged runner/overlay, launcher, live witness, and source
pins under a fresh experiment ID. Preserve zero loaded adapter, rank-32
capacity, three PP receipts, exact model preflight, and the one-token actor
join. Source-pin the new helper and staged bytes; do not edit installed vLLM
or NATURAL1.

CPU gates before another lease: a fixture for the exact wrapper/inner/text
classes and wrong-class rejections; selected source-to-resident name mapping;
per-rank expected layers and quant checks; source-render compile; launcher and
overlay SHA closure; independent review of the exact bytes. Then one
**load-and-resident-only** bounded diagnostic may use the same exclusive
5090 UUIDs 0/1/5, PP3, zero Docker slots, zero swap, at least 2 GiB free VRAM
reserve per selected GPU and 32 GiB host RAM reserve, with a **300-second
service cap / 900 reserved 5090 GPU-seconds maximum**. Stop on the first
attributable guard failure or once all three resident receipts pass; do not
admit an actor during this gate. Reconcile the exact unit, lease and private
TMPDIR cleanup. A later one-token actor requires its own reviewed bounded
control plan and fresh admission. These are proposed budgets, not measured
NATURAL2 results.

## Relevant source SHA-256

- `gemma4_mm.py`: `ee77a4f9884524e35219e8230a65f73eef675f2a23540cb267a25bf7029ea9b7`
- `lora/model_manager.py`: `6695bb7d6373d8f29bb13d6ae31e2ef2a98f8c23a6f37f9147d67cafca5f3302`
- `lora/worker_manager.py`: `7807187ddfd128f6a6dc31820b435dc954f2e9122d254ce7d6484b44076e3522`
- `v1/worker/lora_model_runner_mixin.py`: `fef6092a15d8d37f6fa22495e6106e2e5280180908d61ce43d9ff5bf4eef3f2f`
- `model_executor/models/registry.py`: `a08a98aaae52ced32226aa647f58d682ac600b9572651a9b377b97846bc99212`
