"""ROOT-only head8/head16/head8 S8767 component; no model or optimizer."""
import ast
import copy
import inspect
import textwrap
from pathlib import Path
from types import FunctionType

import local_head8_attention_component_v1 as inherited

for _name, _value in vars(inherited).items():
    if not _name.startswith('__'):
        globals()[_name] = (FunctionType(_value.__code__, globals(), _value.__name__,
            _value.__defaults__, _value.__closure__) if isinstance(_value, FunctionType)
            and _value.__globals__ is vars(inherited) else _value)

CONTRACT = {**copy.deepcopy(inherited.CONTRACT),
    'baseline': 'gemma_short_local_head8_attention_v1',
    'candidate': 'gemma_short_local_head16_attention_v1',
    'cases': [{'length': 8767, 'query_heads': 32, 'kv_heads': 16, 'dimension': 256, 'window': 1024}],
    'execution_order': ['head8_before', 'head16', 'head8_after'],
    'local_GQA2_backward_query_heads': 16, 'baseline_local_GQA2_backward_query_heads': 8,
    'inner_kernel_query_head_chunk': 8, 'deterministic_warn_only': False,
    'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'short_context_limit': 16384,
    'raw_results': 'Each run saves exact BF16 forward/dQ/dK/dV Safetensors after its measured interval.'}


def loop_model(case, chunk):
    result = inherited.loop_model(case, chunk)
    return {**result, 'outer_VJP_calls': result['autograd_calls'],
        'inner8_kernel_calls': result['autograd_calls'] * (chunk // 8),
        'scope': 'Exact local GQA2 loop accounting; outer VJPs halve, inner8 kernel calls and KV bytes do not.'}


def save_raw(out, case_index, label, outputs):
    from safetensors.torch import save_file
    path = Path(out) / f'case_{case_index}_{label}_raw.safetensors'
    if path.exists():
        raise FileExistsError(path)
    values = {name: value.detach().cpu().contiguous() for name, value in
              zip(('forward', 'dQ', 'dK', 'dV'), outputs, strict=True)}
    save_file(values, str(path))
    return {'path': str(path), 'sha256': reused.shared.digest(path),
        'tensor_sha256': {name: reused.shared.tensor_sha(value) for name, value in values.items()},
        'timing_scope': 'Raw result transfer/hash/write is outside unchanged FW/VJP measured intervals.'}


_gate_tree = ast.parse(textwrap.dedent(inspect.getsource(inherited.execution_gate)))
_gate_changes = 0
for _node in ast.walk(_gate_tree):
    if isinstance(_node, ast.Import):
        for _alias in _node.names:
            if _alias.name == 'launch_local_head8_attention_component_parent_v1':
                _alias.name = 'launch_short_local_head16_attention_component_parent_v1'
                _gate_changes += 1
if _gate_changes != 1:
    raise ValueError('Exact inherited component parent import changed')
exec(compile(ast.fix_missing_locations(_gate_tree), __file__, 'exec'), globals())

_run_tree = ast.parse(textwrap.dedent(inspect.getsource(inherited.run)))
_changes = {'imports': 0, 'forward': 0, 'label': 0, 'loops': 0, 'raw': 0, 'COMMON': 0}
for _node in ast.walk(_run_tree):
    if isinstance(_node, ast.Import):
        for _alias in _node.names:
            if _alias.name in ('gemma_tiled_efficient_training_v8', 'gemma_local_head8_attention_v1'):
                _alias.name = {'gemma_tiled_efficient_training_v8': CONTRACT['baseline'],
                    'gemma_local_head8_attention_v1': CONTRACT['candidate']}[_alias.name]
                _changes['imports'] += 1
    if isinstance(_node, ast.If) and ast.unparse(_node.test) == 'candidate._LocalHead8Backward.forward is not baseline._ReleasedInputsBackward.forward':
        _node.test = ast.parse('candidate._GuardedLocalHead16Backward.forward is not baseline.local._LocalHead8Backward.forward', mode='eval').body
        _changes['forward'] += 1
    if isinstance(_node, ast.Call) and ast.unparse(_node.func) == "label.startswith":
        _node.args[0].value = 'head8'; _changes['label'] += 1
    if isinstance(_node, ast.Call) and ast.unparse(_node.func) == 'torch.use_deterministic_algorithms':
        _node.keywords.append(ast.keyword(arg='warn_only', value=ast.Constant(False)))
        _changes['COMMON'] += 1
    if isinstance(_node, ast.Dict):
        for _key, _value in zip(_node.keys, _node.values):
            if isinstance(_key, ast.Constant) and _key.value in ('baseline4', 'candidate8'):
                _key.value, _value.args[1].value = ('head8', 8) if _key.value == 'baseline4' else ('head16', 16)
                _changes['loops'] += 1
    if isinstance(_node, ast.Call) and ast.unparse(_node.func) == 'runs.append':
        _node.args[0].keys.append(ast.Constant('raw_results'))
        _node.args[0].values.append(ast.parse('save_raw(out, case_index, label, outputs)', mode='eval').body)
        _changes['raw'] += 1
if _changes != {'imports': 2, 'forward': 1, 'label': 1, 'loops': 2, 'raw': 1, 'COMMON': 1}:
    raise ValueError('Exact inherited component run boundaries changed: ' + repr(_changes))
exec(compile(ast.fix_missing_locations(_run_tree), __file__, 'exec'), globals())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
