"""Prepare a private experimental config exception; preserve the installed guard."""
import ast
import copy
import difflib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guard_function(source, use_eagle):
    tree = ast.parse(source)
    candidates = [node for node in ast.walk(tree) if isinstance(node, ast.If)
        and ast.unparse(node.test) == 'self.cache_config.kv_sharing_fast_prefill'
        and any(isinstance(child, ast.Constant) and isinstance(child.value, str)
            and child.value.startswith('Fast prefill optimization for KV sharing is not ')
            for child in ast.walk(node))]
    assert len(candidates) == 1
    guard = copy.deepcopy(candidates[0])
    guard.body = [next(node for node in guard.body if isinstance(node, ast.If))]
    function = ast.parse('def check(self):\n    pass').body[0]
    function.body = [guard]
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function, use_eagle], type_ignores=[])),
        '<private-fast-prefill-config-guard>', 'exec'), namespace)
    return namespace


def fixture():
    spec = NS(method='mtp', num_speculative_tokens=4, rejection_sample_method='standard',
        draft_model_config=NS(quantization=None, dtype='torch.bfloat16'))
    return NS(cache_config=NS(kv_sharing_fast_prefill=True, cache_dtype='auto'),
        speculative_config=spec, use_v2_model_runner=True,
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
        scheduler_config=NS(async_scheduling=True),
        model_config=NS(model='/model', quantization='compressed-tensors', dtype='torch.bfloat16',
            max_model_len=32768, hf_text_config=NS(model_type='gemma4_text', hidden_size=1536,
                num_hidden_layers=35, num_kv_shared_layers=20)))


if __name__ == '__main__':
    report = json.loads((HERE / 'report.json').read_text())
    routing = json.loads((HERE / 'row_routing_CPU_v358.json').read_text())
    assert report['passed'] and routing['passed'] and not routing['CUDA_initialized']
    row = report['source_manifest']['config/vllm.py']
    original = Path(row['path'])
    assert sha(original) == row['sha256']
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
                    and self.model_config.model == "/model"
                    and self.model_config.quantization == "compressed-tensors"
                    and str(self.model_config.dtype) == "torch.bfloat16"
                    and self.model_config.max_model_len == 32768
                    and self.cache_config.cache_dtype in ("auto", "bfloat16")
                    and self.model_config.hf_text_config.model_type == "gemma4_text"
                    and self.model_config.hf_text_config.hidden_size == 1536
                    and self.model_config.hf_text_config.num_hidden_layers == 35
                    and self.model_config.hf_text_config.num_kv_shared_layers == 20'''
    replacement = anchor.replace('and self.speculative_config.use_eagle()',
        'and self.speculative_config.use_eagle()\n                and not (\n' + allowed + '\n                )')
    assert native.count(anchor) == 1
    candidate = native.replace(anchor, replacement)
    assert candidate.count(replacement) == 1 and candidate.replace(replacement, anchor) == native
    compile(candidate, '<private-config-overlay>', 'exec')
    spec_source = Path(report['source_manifest']['config/speculative.py']['path'])
    assert sha(spec_source) == report['source_manifest']['config/speculative.py']['sha256']
    cls = next(node for node in ast.parse(spec_source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == 'SpeculativeConfig')
    method = copy.deepcopy(next(node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == 'use_eagle'))
    method.decorator_list = []
    before, after = guard_function(native, method), guard_function(candidate, method)
    checks = []
    def rejected(namespace, config):
        spec = config.speculative_config
        if spec is not None:
            spec.use_eagle = lambda: namespace['use_eagle'](spec)
        try:
            namespace['check'](config)
        except ValueError:
            return True
        return False
    for enabled in (False, True):
        for name in (None, 'mtp', 'eagle', 'eagle3', 'dflash', 'dspark', 'draft_model', 'ngram_gpu'):
            config = fixture()
            config.cache_config.kv_sharing_fast_prefill = enabled
            if name is None:
                config.speculative_config = None
            else:
                config.speculative_config.method = name
            old, new = rejected(before, config), rejected(after, config)
            assert old == new or (enabled and name == 'mtp' and old and not new)
            checks.append(dict(enabled=enabled, method=name, native_rejected=old, candidate_rejected=new))
    invalid = [('use_v2_model_runner', False), ('parallel_config.tensor_parallel_size', 2),
        ('parallel_config.pipeline_parallel_size', 2), ('scheduler_config.async_scheduling', False),
        ('speculative_config.num_speculative_tokens', 2), ('speculative_config.rejection_sample_method', 'synthetic'),
        ('speculative_config.draft_model_config.quantization', 'fp8'),
        ('speculative_config.draft_model_config.dtype', 'torch.float16'),
        ('model_config.model', '/different'), ('model_config.quantization', None),
        ('model_config.dtype', 'torch.float16'), ('model_config.max_model_len', 16384),
        ('cache_config.cache_dtype', 'fp8'), ('model_config.hf_text_config.model_type', 'other'),
        ('model_config.hf_text_config.hidden_size', 2560), ('model_config.hf_text_config.num_hidden_layers', 42),
        ('model_config.hf_text_config.num_kv_shared_layers', 0)]
    for field, value in invalid:
        config = fixture()
        names = field.split('.')
        owner = config
        for name in names[:-1]:
            owner = getattr(owner, name)
        setattr(owner, names[-1], value)
        assert rejected(before, config) and rejected(after, config)
    output = original.parents[2] / 'experimental_v359/vllm_config.py'
    output.parent.mkdir(exist_ok=False)
    with output.open('x') as stream:
        stream.write(candidate)
    (HERE / 'guard_v359.patch').write_text(''.join(difflib.unified_diff(native.splitlines(True),
        candidate.splitlines(True), fromfile='native/vllm/config/vllm.py', tofile='private/vllm/config/vllm.py')))
    result = dict(passed=True, native_guard_sha256=sha(original), private_overlay=str(output),
        private_overlay_sha256=sha(output), exact_inverse=True, original_guard_cases=checks,
        invalid_configuration_cases=len(invalid), CPU_routing_evidence_sha256=sha(HERE / 'row_routing_CPU_v358.json'),
        preparation_source_sha256=sha(Path(__file__)), installed_environment_modified=False,
        GPU_admitted=False, native_constructor_run=False, native_model_qualified=False,
        scope='Private unmounted source overlay only. Permit only explicit originalE2B/QAT/BF16/32K/TP1/PP1/'
            'async/V2/MTP4/standard configuration through the known generic guard. Other native source bytes '
            'restore exactly.16native guard fixtures and17invalid configurations pass. This is an experimental '
            'configuration exception, not evidence of model compatibility, correctness, accuracy or performance.')
    with (HERE / 'overlay_CPU_v359.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, guard_cases=len(checks), invalid_cases=len(invalid),
        installed_environment_modified=False, GPU_admitted=False)))
