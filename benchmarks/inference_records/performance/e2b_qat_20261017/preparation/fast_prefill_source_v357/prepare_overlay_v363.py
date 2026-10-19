"""Exercise native draft-config derivation with an isolated target/assistant guard."""
import ast
import copy
from dataclasses import dataclass, replace
import difflib
import json
from pathlib import Path
import runpy
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
previous = runpy.run_path(str(HERE / 'prepare_overlay_v359.py'))
sha, guard_function, fixture = (previous[name] for name in ('sha', 'guard_function', 'fixture'))


if __name__ == '__main__':
    report = json.loads((HERE / 'report.json').read_text())
    original = Path(report['source_manifest']['config/vllm.py']['path'])
    assert sha(original) == report['source_manifest']['config/vllm.py']['sha256']
    native = original.read_text()
    anchor = '''                and self.speculative_config.use_eagle()
            ):
                raise ValueError(
                    "Fast prefill optimization for KV sharing is not "'''
    allowed = '''                    self.use_v2_model_runner
                    and self.speculative_config.method == "mtp"
                    and self.speculative_config.num_speculative_tokens == 4
                    and self.speculative_config.rejection_sample_method == "standard"
                    and self.speculative_config.draft_model_config.quantization is None
                    and str(self.speculative_config.draft_model_config.dtype) == "torch.bfloat16"
                    and self.parallel_config.tensor_parallel_size == 1
                    and self.parallel_config.pipeline_parallel_size == 1
                    and self.scheduler_config.async_scheduling
                    and str(self.model_config.dtype) == "torch.bfloat16"
                    and self.model_config.max_model_len == 32768
                    and self.cache_config.cache_dtype in ("auto", "bfloat16")
                    and self.model_config.hf_text_config.model_type == "gemma4_text"
                    and (
                        (self.model_config.model == "/model"
                         and self.model_config.quantization == "compressed-tensors"
                         and self.model_config.hf_text_config.hidden_size == 1536
                         and self.model_config.hf_text_config.num_hidden_layers == 35
                         and self.model_config.hf_text_config.num_kv_shared_layers == 20)
                        or
                        (self.model_config.model == "/reference/assistant"
                         and self.model_config.quantization is None
                         and self.model_config.hf_config.model_type == "gemma4_assistant"
                         and self.model_config.hf_text_config.hidden_size == 256
                         and self.model_config.hf_text_config.num_hidden_layers == 4
                         and self.model_config.hf_text_config.num_kv_shared_layers == 4)
                    )'''
    replacement = anchor.replace('and self.speculative_config.use_eagle()',
        'and self.speculative_config.use_eagle()\n                and not (\n' + allowed + '\n                )')
    assert native.count(anchor) == 1
    candidate = native.replace(anchor, replacement)
    assert candidate.replace(replacement, anchor) == native
    compile(candidate, '<private-target-assistant-overlay>', 'exec')
    spec_path = Path(report['source_manifest']['config/speculative.py']['path'])
    assert sha(spec_path) == report['source_manifest']['config/speculative.py']['sha256']
    cls = next(node for node in ast.parse(spec_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == 'SpeculativeConfig')
    method = copy.deepcopy(next(node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == 'use_eagle'))
    method.decorator_list = []
    before, after = guard_function(native, method), guard_function(candidate, method)
    def rejected(namespace, config):
        spec = config.speculative_config
        if spec is not None:
            spec.use_eagle = lambda: namespace['use_eagle'](spec)
        try:
            namespace['check'](config)
        except ValueError:
            return True
        return False
    def config(assistant=False):
        value = fixture()
        value.model_config.hf_config = NS(model_type='gemma4')
        draft = copy.deepcopy(value.model_config)
        draft.model, draft.quantization = '/reference/assistant', None
        draft.hf_config.model_type = 'gemma4_assistant'
        draft.hf_text_config.hidden_size = 256
        draft.hf_text_config.num_hidden_layers = draft.hf_text_config.num_kv_shared_layers = 4
        value.speculative_config.draft_model_config = draft
        if assistant:
            value.model_config = draft
        return value
    cases = []
    for assistant in (False, True):
        for enabled in (False, True):
            for name in (None, 'mtp', 'eagle', 'eagle3', 'dflash', 'dspark', 'draft_model', 'ngram_gpu'):
                value = config(assistant)
                value.cache_config.kv_sharing_fast_prefill = enabled
                if name is None:
                    value.speculative_config = None
                else:
                    value.speculative_config.method = name
                old, new = rejected(before, value), rejected(after, value)
                assert old == new or (enabled and name == 'mtp' and old and not new)
                cases.append(dict(assistant=assistant, enabled=enabled, method=name,
                    native_rejected=old, candidate_rejected=new))
    invalid = [('use_v2_model_runner', False), ('parallel_config.tensor_parallel_size', 2),
        ('parallel_config.pipeline_parallel_size', 2), ('scheduler_config.async_scheduling', False),
        ('speculative_config.num_speculative_tokens', 2), ('speculative_config.rejection_sample_method', 'synthetic'),
        ('speculative_config.draft_model_config.quantization', 'fp8'),
        ('speculative_config.draft_model_config.dtype', 'torch.float16'),
        ('model_config.model', '/different'), ('model_config.dtype', 'torch.float16'),
        ('model_config.max_model_len', 16384), ('cache_config.cache_dtype', 'fp8'),
        ('model_config.hf_text_config.model_type', 'other'), ('model_config.hf_text_config.hidden_size', 42),
        ('model_config.hf_text_config.num_hidden_layers', 42), ('model_config.hf_text_config.num_kv_shared_layers', 0)]
    for assistant in (False, True):
        for field, changed in invalid:
            value = config(assistant)
            names = field.split('.')
            owner = value
            for name in names[:-1]:
                owner = getattr(owner, name)
            setattr(owner, names[-1], changed)
            assert rejected(before, value) and rejected(after, value)
    # Execute the native Gemma4Speculator method, including both replace calls.
    draft_source = Path(report['source_manifest']['v1/worker/gpu/spec_decode/gemma4/speculator.py']['path'])
    assert sha(draft_source) == '9991210d7babd2caf2cd10797ca8688543dedeafbc3b86bc7c979c1a6ae9f949'
    cls = next(node for node in ast.parse(draft_source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == 'Gemma4Speculator')
    create = copy.deepcopy(next(node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == '_create_draft_vllm_config'))
    namespace = dict(replace=replace)
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, create], type_ignores=[])),
        '<native-draft-config-derivation>', 'exec'), namespace)
    @dataclass
    class Attention:
        backend: str = 'TRITON_ATTN'
    @dataclass
    class Config:
        model_config: object
        cache_config: object
        speculative_config: object
        parallel_config: object
        scheduler_config: object
        use_v2_model_runner: bool
        attention_config: object
        def __post_init__(self):
            assert not rejected(after, self)
    target = config()
    target = Config(**vars(target), attention_config=Attention())
    derived = namespace['_create_draft_vllm_config'](NS(vllm_config=target,
        speculative_config=target.speculative_config))
    assert derived.model_config is target.speculative_config.draft_model_config
    assert derived.attention_config.backend == target.attention_config.backend == 'TRITON_ATTN'
    assert derived.cache_config is target.cache_config and derived.cache_config.kv_sharing_fast_prefill
    assert rejected(before, target) and rejected(before, derived)
    assert not rejected(after, target) and not rejected(after, derived)
    output = original.parents[2] / 'experimental_v363/vllm_config.py'
    output.parent.mkdir(exist_ok=False)
    output.write_text(candidate)
    (HERE / 'guard_v363.patch').write_text(''.join(difflib.unified_diff(native.splitlines(True),
        candidate.splitlines(True), fromfile='native/vllm/config/vllm.py', tofile='private/vllm/config/vllm.py')))
    result = dict(passed=True, private_overlay=str(output), private_overlay_sha256=sha(output),
        native_guard_sha256=sha(original), exact_inverse=True, native_guard_cases=cases,
        invalid_configuration_cases=2 * len(invalid), native_draft_derivation_body_executed=True,
        config_constructor_and_replace_are_fixtures=True, target_cache_remains_shared=True,
        assistant_has_no_fast_prefill_model_path='kv_sharing_fast_prefill' not in
            Path(report['source_manifest']['model_executor/models/gemma4_mtp.py']['path']).read_text(),
        installed_environment_modified=False, GPU_admitted=False,
        preparation_source_sha256=sha(Path(__file__)),
        scope='Private unmounted target/assistant configuration exception.32native guard cases and32invalid '
            'configurations pass. Exact native draft derivation runs with dataclass config/replace fixtures. '
            'No native constructor/model/CUDA or numerical/quality qualification; actual cache/backend composition remains open.')
    assert result['assistant_has_no_fast_prefill_model_path']
    (HERE / 'overlay_CPU_v363.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, native_guard_cases=len(cases), invalid_cases=2 * len(invalid),
        native_draft_derivation_body_executed=True, GPU_admitted=False)))
