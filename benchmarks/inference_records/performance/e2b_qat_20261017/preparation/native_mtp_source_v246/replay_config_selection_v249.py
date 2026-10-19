"""Reproduce the recorded native tokenizer/dtype/draft-quantization AST checks."""
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

HERE = Path(__file__).resolve().parent


if __name__ == '__main__':
    recorded = json.loads((HERE/'config_selection_CPU_v249.json').read_text())
    paths = [Path(path) for path in recorded['source_sha256']]
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == recorded['source_sha256'][str(path)] for path in paths)
    helper = next(node for node in ast.parse(paths[0].read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == 'get_draft_quant_config')
    cls = next(node for node in ast.parse(paths[1].read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == 'VllmConfig')
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
        and node.name in ('_get_quantization_config', 'get_quantization_config')]
    for node in methods:
        node.decorator_list = []
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *methods], type_ignores=[])),
        '<pinned-native-quant-config>', 'exec'), namespace)
    sys.modules['vllm'] = ModuleType('vllm')
    platform = ModuleType('vllm.platforms')
    platform.current_platform = NS()
    sys.modules['vllm.platforms'] = platform
    native = NS(_get_quantization_config=namespace['_get_quantization_config'])
    namespace['VllmConfig'] = native
    native.get_quantization_config = namespace['get_quantization_config']
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, helper], type_ignores=[])),
        '<pinned-native-draft-quant-config>', 'exec'), namespace)
    config = NS(speculative_config=NS(draft_model_config=NS(quantization=None)),
        load_config=object(), quant_config=object())
    assert namespace['get_draft_quant_config'](config) is None
    config.speculative_config.draft_model_config = None
    assert namespace['get_draft_quant_config'](config) is None
    constructor = next(node for node in ast.walk(ast.parse(paths[2].read_text()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'ModelConfig'
        and any(key.arg == 'runner' and isinstance(key.value, ast.Constant) and key.value.value == 'draft'
            for key in node.keywords))
    keys = {key.arg: key.value for key in constructor.keywords}
    context = NS(model='/assistant', use_heterogeneous_vocab=False,
        target_model_config=NS(tokenizer='/model', dtype='original_bfloat16'), quantization=None)
    selected = {key: eval(compile(ast.Expression(keys[key]), '<pinned-native-draft-config>', 'eval'),
        {'self': context}) for key in ('tokenizer', 'dtype', 'quantization')}
    assert selected == recorded['actual_native_draft_selection']
    print(json.dumps(dict(passed=True, actual_native_draft_selection=selected,
        scope=recorded['scope']), indent=2))
