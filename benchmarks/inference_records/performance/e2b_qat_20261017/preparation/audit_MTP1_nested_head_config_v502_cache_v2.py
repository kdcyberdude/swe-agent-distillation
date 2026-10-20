"""CPU-only native configuration controls; no model execution or GPU proof."""
import ast
import copy
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoConfig, PretrainedConfig


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(path, name, methods=None):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if getattr(n, 'name', None) == name)
    if methods is not None:
        node = ast.ClassDef(name=name, bases=[], keywords=[], decorator_list=[],
            body=[n for n in node.body if getattr(n, 'name', None) in methods])
    return node


def main():
    assert not torch.cuda.is_initialized()
    source = Path('/source')
    model = source / 'fp32_head_source_v502_cache/vllm/config/model.py'
    vllm = source / 'batch_invariance_source_v502_cache/config/vllm.py'
    logits = source / 'fp32_head_source_v502_cache/model_executor/layers/logits_processor.py'
    draft = source / 'head_native_binding_v761/config/speculative.py'
    expected = {model: 'f4168b67cc93ce72ff2a6d4c66974223e32fd0f1fab4c05e44bd68a275e18d69',
        vllm: '956b812e5a719bcbfa3a3958801361b38b9c928c96b8c073311bbb96376dfb7a',
        logits: '6b0603d67b0c756253c2fdc882a3896d2e873a16e9aa2ef877aabca8d36bdb5f'}
    assert all(sha(path) == digest for path, digest in expected.items())
    context = {}
    namespace = dict(torch=torch, copy=copy, replace=replace, PretrainedConfig=PretrainedConfig,
        _STR_DTYPE_TO_TORCH_DTYPE=dict(float32=torch.float32, bfloat16=torch.bfloat16),
        current_platform=SimpleNamespace(supported_dtypes=[torch.float32, torch.bfloat16],
            use_all_gather=lambda: False), logger=SimpleNamespace(debug_once=lambda *args: None),
        get_current_vllm_config=lambda: context['config'])
    model_class = extract(model, 'ModelConfig', {'_apply_dict_overrides', '_update_nested', 'head_dtype'})
    get_dtype = extract(model, '_get_head_dtype')
    with_config = next(n for n in extract(vllm, 'VllmConfig').body if getattr(n, 'name', None) == 'with_hf_config')
    processor_class = extract(logits, 'LogitsProcessor', {'__init__'})
    processor_class.bases = [ast.Attribute(value=ast.Attribute(value=ast.Name(id='torch', ctx=ast.Load()),
        attr='nn', ctx=ast.Load()), attr='Module', ctx=ast.Load())]
    draft_class = extract(draft, 'SpeculativeConfig', {'compose_draft_hf_overrides'})
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    module = ast.Module(body=[future, model_class, get_dtype, with_config, processor_class, draft_class], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), '<exact-native-nested-head-controls>', 'exec'), namespace)
    NativeModel = namespace['ModelConfig']
    NativeModel.get_model_arch_config = lambda self: None

    @dataclass
    class Config:
        model_config: object

    Config.with_hf_config = namespace['with_hf_config']
    raw = json.loads(Path('/model-config.json').read_text())
    assert raw['architectures'] == ['Gemma4ForConditionalGeneration'] and raw['model_type'] == 'gemma4'
    original = AutoConfig.for_model(raw['model_type'], **{key: value for key, value in raw.items() if key != 'model_type'})
    original_dict = original.to_dict()
    cases = []
    for name, outer, nested, expected_outer, expected_processor in [
        ('default', None, None, torch.bfloat16, torch.bfloat16),
        ('outer_only_reproduces_GPU_failure', 'float32', None, torch.float32, torch.bfloat16),
        ('nested_only', None, 'float32', torch.bfloat16, torch.float32),
        ('outer_and_nested', 'float32', 'float32', torch.float32, torch.float32),
        ('explicit_model', 'model', 'model', torch.bfloat16, torch.bfloat16),
        ('explicit_BF16', 'bfloat16', 'bfloat16', torch.bfloat16, torch.bfloat16)]:
        hf = copy.deepcopy(original)
        if outer is not None:
            hf.head_dtype = outer
        native = NativeModel()
        native.hf_config, native.dtype, native.runner_type = hf, torch.bfloat16, 'generate'
        native.is_multimodal_model = True
        if nested is not None:
            native._apply_dict_overrides(hf, {'text_config': {'head_dtype': nested}})
        assert isinstance(hf.text_config, PretrainedConfig)
        assert native.head_dtype == expected_outer
        language = Config(native).with_hf_config(hf.text_config, architectures=['Gemma4ForCausalLM'])
        context['config'] = language
        processor = namespace['LogitsProcessor'](262144, soft_cap=30.)
        assert processor.head_dtype == expected_processor and processor.soft_cap == 30.
        assert language.model_config.dtype == torch.bfloat16
        cases.append(dict(name=name, outer_head_dtype=str(native.head_dtype),
            language_head_dtype=str(language.model_config.head_dtype),
            constructed_processor_dtype=str(processor.head_dtype), passed=True))
    assert original.to_dict() == original_dict
    sentinel = lambda value: value
    namespace['SpeculativeConfig'].hf_config_override = sentinel
    proposed = {'head_dtype': 'float32', 'text_config': {'head_dtype': 'float32'}}
    assert namespace['SpeculativeConfig'].compose_draft_hf_overrides(proposed) is sentinel
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(passed=True, configuration_cases=cases,
        native_dictionary_draft_override_excluded=True, original_config_unchanged=True,
        proposed_target_only_dictionary=proposed, GPU_initialized=False,
        model_config_sha256=sha(Path('/model-config.json')),
        source_sha256={str(path): sha(path) for path in [model, vllm, logits, draft]},
        limitations='Actual Transformers config objects and exact extracted native configuration/processor '
            'methods only. Architecture selection and platform/worker context are stubbed. No model, '
            'GPU tensor, target/draft runtime, production graph, numerical, quality or MFU qualification.')))


if __name__ == '__main__':
    main()
