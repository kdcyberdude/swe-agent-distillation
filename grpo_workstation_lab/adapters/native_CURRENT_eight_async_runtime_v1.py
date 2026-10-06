"""One short CURRENT candidate; immutable numerical CORE and state gates retained."""
import ast
import inspect
import textwrap
from types import FunctionType

import native_CURRENT_shared_MLP_stream_runtime_v1 as original
import native_CURRENT_eight_async_gate_v1 as gate

globals().update({name: value for name, value in vars(original).items() if not name.startswith('__')})
# This is the immutable numerical CORE record, not the new execution source map.
PACKET = original.PACKET
PROFILE = gate.PROFILE
DELTA = {**original.DELTA, **gate.EXECUTION_FIELDS}
for _name, _value in vars(original).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(original):
        globals()[_name] = bound(_value, globals())


def method_tree(name):
    tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(original.CurrentRuntime, name))))
    changes = {'caller': 0, 'qualification': 0, 'field': 0, 'allocator': 0}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == 'BASE_shared_host_MLP_stream_attention_caller_v1':
                    alias.name = 'BASE_shared_host_MLP_eight_stream_attention_caller_v1'; changes['caller'] += 1
        elif isinstance(node, ast.Call) and ast.unparse(node) == 'common.stream_runtime_gates(self.manifest)' and name == 'backward':
            node.func = ast.Attribute(ast.Name('gate', ast.Load()), 'source_gate', ast.Load()); changes['qualification'] += 1
        elif isinstance(node, ast.Constant) and node.value == 'actual_four_stream_scope':
            node.value = 'actual_eight_stream_scope'; changes['field'] += 1
        elif isinstance(node, ast.Dict) and name == 'before_clip' and any(
                isinstance(key, ast.Constant) and key.value == 'scope_closed_before_inspection' for key in node.keys):
            node.keys.append(ast.Constant('actual_eight_async_allocator'))
            node.values.append(ast.parse('gate.allocator_snapshot(self, device)', mode='eval').body); changes['allocator'] += 1
    expected = {'backward': {'caller': 1, 'qualification': 1, 'field': 0, 'allocator': 0},
        'close_backward': {'caller': 1, 'qualification': 0, 'field': 0, 'allocator': 0},
        'before_clip': {'caller': 0, 'qualification': 0, 'field': 1, 'allocator': 1}}[name]
    require(changes == expected, 'Only exact caller/qualification/scope/allocator seams may change: ' + name)
    return ast.fix_missing_locations(tree)


_methods = {name: bound(value, globals()) if isinstance(value, FunctionType) else value
    for name, value in vars(original.CurrentRuntime).items() if name not in ('__dict__', '__weakref__')}
for _name in ('backward', 'close_backward', 'before_clip'):
    _scope = dict(globals()); exec(compile(method_tree(_name), __file__, 'exec'), _scope)
    _methods[_name] = bound(_scope[_name], globals())
CurrentRuntime = type('CurrentRuntime', (), _methods)
_runtime_contract = CurrentRuntime.runtime_contract
_step = CurrentRuntime.step
_parent_ready = parent_cpu_ready


def runtime_contract(self, args):
    result = _runtime_contract(self, args)
    profile = {**result['controlled_CURRENT_execution'], 'eight_async_execution': self.manifest['eight_async_execution']}
    return {**result, 'controlled_CURRENT_execution': profile}


def step(self, policy, optimizer):
    gate.source_gate(self.manifest)
    gate.allocator_snapshot(self, self.namespace['torch'].device('cuda', self.namespace['dist'].get_rank()))
    return _step(self, policy, optimizer)


CurrentRuntime.runtime_contract = runtime_contract
CurrentRuntime.step = step


def parent_cpu_ready(args, manifest, selected, earned_original_gate=None):
    result = _parent_ready(args, manifest, selected, earned_original_gate)
    profile = {**result['runtime_contract']['controlled_CURRENT_execution'], 'eight_async_execution': manifest['eight_async_execution']}
    result['runtime_contract'] = {**result['runtime_contract'], 'controlled_CURRENT_execution': profile}
    return result


def run(args, selected):
    # Same reviewed metadata sidecar, independently checking each native audit.
    import native_CURRENT_candidate_audit_provenance_gate_v1 as sidecar
    manifest = json.loads(args.runtime_manifest.read_text())
    gate.source_gate(manifest)
    metadata = sidecar.source_gate(manifest)
    require(all(manifest['source_sha256'].get(name) == digest for name, digest in metadata['source_sha256'].items()),
        'Original reviewed native-audit source identity must remain pinned')
    constants = list(CurrentRuntime.before_clip.__code__.co_consts)
    require(constants.count(sidecar.FIELDS) == 1, 'Exactly one original preclip field tuple required')
    constants[constants.index(sidecar.FIELDS)] = tuple(field for field in sidecar.FIELDS if field != 'parity')
    after_audit = bound(FunctionType(CurrentRuntime.before_clip.__code__.replace(co_consts=tuple(constants)), globals()), globals())
    metadata_before = bound(sidecar.CandidateRuntime.before_clip,
        {**vars(sidecar), '_original_after_audit': after_audit})
    class CandidateRuntime(CurrentRuntime):
        def runtime_contract(self, request):
            return sidecar.augment_runtime_contract(super().runtime_contract(request), self.manifest)
        before_clip = metadata_before
    cpu = bound(_cpu_ready, {**globals(), 'CurrentRuntime': CandidateRuntime})
    ready = bound(cpu_ready, {**globals(), '_cpu_ready': cpu})
    execute = bound(original.run, {**globals(), 'cpu_ready': ready})
    return execute(args, selected)
