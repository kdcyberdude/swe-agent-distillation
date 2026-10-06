"""HELD exact candidate-only stream successor; all setup/teardown charged to C."""
import time
STREAM_ENTRY_STARTED = time.monotonic_ns()
import ast
import copy
from pathlib import Path
from types import FunctionType
import launch_BASE_shared_host_MLP_cycle_parent_v1 as _stream_parent_source
import BASE_shared_host_MLP_stream_cycle_common_v1 as _stream_parent_common

globals().update({name: value for name, value in vars(_stream_parent_source).items() if not name.startswith('__')})
tree = copy.deepcopy(_stream_parent_source.tree)
_changes = {'common': 0, 'worker': 0, 'identity': 0, 'sources': 0, 'timer': 0, 'ports': 0}
for _node in ast.walk(tree):
    if isinstance(_node, ast.Import):
        for _alias in _node.names:
            if _alias.name == 'BASE_shared_host_MLP_cycle_common_v1':
                _alias.name = 'BASE_shared_host_MLP_stream_cycle_common_v1'; _changes['common'] += 1
    elif isinstance(_node, ast.Constant):
        if _node.value == 'RESUMBASESHAREDMLP1':
            _node.value = _stream_parent_common.IDENT; _changes['identity'] += 1
        elif type(_node.value) is int and _node.value in (29806, 29807):
            _node.value = {29806: 29823, 29807: 29824}[_node.value]; _changes['ports'] += 1
    elif isinstance(_node, ast.BinOp) and ast.unparse(_node) == "LAB / 'adapters/BASE_shared_host_MLP_cycle_worker_v1.py'":
        _node.right.value = 'adapters/BASE_shared_host_MLP_stream_cycle_worker_v1.py'; _changes['worker'] += 1
    elif isinstance(_node, ast.Assign) and len(_node.targets) == 1:
        if ast.unparse(_node.targets[0]) == 'EXECUTION_SOURCES':
            _node.value.elts.extend(ast.Constant(name) for name in (
                'orchestration/launch_BASE_shared_host_MLP_stream_cycle_parent_v1.py',
                'adapters/BASE_shared_host_MLP_stream_cycle_common_v1.py',
                'adapters/BASE_shared_host_MLP_stream_cycle_worker_v1.py',
                'adapters/BASE_shared_host_MLP_stream_attention_caller_v1.py',
                'adapters/gemma_V8_four_stable_streams_component_v1.py'))
            _changes['sources'] += 1
        elif ast.unparse(_node.targets[0]) == 'ENTRY_STARTED':
            _node.value = ast.Name('STREAM_ENTRY_STARTED', ast.Load()); _changes['timer'] += 1
if _changes != {'common': 2, 'worker': 1, 'identity': 2, 'sources': 1, 'timer': 1, 'ports': 4}:
    raise RuntimeError('Only exact namespace/stream source/timer/ports may change: ' + str(_changes))
# The inherited file's main guard would dispatch before the scope/proof wrappers
# below are installed when this new entry is executed directly.
_entry_guards = [node for node in tree.body if isinstance(node, ast.If)
    and ast.unparse(node.test) == "__name__ == '__main__'"]
if len(_entry_guards) != 1: raise RuntimeError('One exact inherited early main guard required')
tree.body.remove(_entry_guards[0])
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), globals())
_build = build
_original_review_gate = review_gate
_MLP_common = _stream_parent_common
include_reviewed_sources = _stream_parent_source.include_reviewed_sources
_MLP_build = FunctionType(_stream_parent_source.build.__code__, globals(), argdefs=_stream_parent_source.build.__defaults__)


def build(identity):
    manifest, payloads = _MLP_build(identity)
    manifest['actual_attention_stream_components'] = copy.deepcopy(_stream_parent_common.STREAM_COMPONENTS)
    qualified = _stream_parent_common.stream_runtime_gates({
        'actual_attention_stream_components': manifest['actual_attention_stream_components']})
    for relative, digest in qualified['source_sha256'].items():
        prior = manifest['source_sha256'].get(relative)
        if prior is not None and prior != digest: raise RuntimeError('Actual stream proof source conflicts')
        manifest['source_sha256'][relative] = digest
    return manifest, payloads


def review_gate(manifest):
    _original_review_gate(manifest)
    _stream_parent_common.mlp_runtime_gates(manifest)
    _stream_parent_common.stream_runtime_gates(manifest)


_original_build_packed = build_packed
def build_packed(path):
    review_gate(json.loads(path.read_text()))
    return _original_build_packed(path)

if __name__ == '__main__': main()
