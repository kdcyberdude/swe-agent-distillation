"""ROOT closed CURRENT baseline/new-eight pair; original raw/state/timer gates unchanged."""
import ast
import inspect
from types import FunctionType, SimpleNamespace
import root_verify_actual_native_CURRENT_shared_MLP_stream_cycle_v1 as __reader_original

globals().update({name: value for name, value in vars(__reader_original).items() if not name.startswith('__')})
import sys
sys.path.insert(0, str(LAB / 'adapters'))
import native_CURRENT_eight_async_gate_v1 as eight
for _name, _value in vars(__reader_original).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__reader_original):
        result = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        result.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = result
_eight_original_load_arm = __reader_original.load_arm
_candidate_close = LAB / 'orchestration/root_close_native_CURRENT_eight_async_cycle_v1.py'
_candidate_fresh = LAB / 'orchestration/root_close_native_CURRENT_eight_async_original_fresh_v1.py'


def load_arm(spec, arm, packet):
    if arm == 'baseline': return _eight_original_load_arm(spec, arm, packet)
    require(arm == 'candidate', 'Only saved original baseline and one new candidate admitted')
    routes = {'root_close_native_CURRENT_shared_MLP_stream_cycle_v1': 'root_close_native_CURRENT_eight_async_cycle_v1',
        'root_close_native_CURRENT_original_factory_fresh_v2': 'root_close_native_CURRENT_eight_async_original_fresh_v1'}
    def import_bound(name): return __reader_original.importlib.import_module(routes.get(name, name))
    namespace = {**_eight_original_load_arm.__globals__, 'CLOSE_HELPER': {'path': str(_candidate_close), 'sha256': sha(_candidate_close)},
        'FRESH_HELPER': {'path': str(_candidate_fresh), 'sha256': sha(_candidate_fresh)}, 'require_scope': eight.require_scope,
        'importlib': SimpleNamespace(import_module=import_bound)}
    result = FunctionType(_eight_original_load_arm.__code__, namespace, argdefs=_eight_original_load_arm.__defaults__)(spec, arm, packet)
    eight.source_gate(result['manifest'])
    require(result['manifest']['id'] == eight.IDENT, 'Exact new candidate namespace required')
    return result


def normalized_contract(contract):
    result = json.loads(json.dumps(contract))
    for key, value in eight.EXECUTION_FIELDS.items():
        require(result.get(key) == value, 'Exact source-qualified execution delta required: ' + key)
        if key in eight.original.DELTA: result[key] = eight.original.DELTA[key]
        else: result.pop(key)
    return result


def semantic_runtime(runtime, arm):
    result = __reader_original.semantic_runtime(runtime, arm)
    if arm == 'candidate':
        profile = result['controlled_CURRENT_execution']
        require(profile['profile'] == eight.PROFILE, 'New stream/allocator profile may not masquerade as original four')
        descriptor = profile.pop('eight_async_execution')
        eight.source_gate({'eight_async_execution': descriptor}, require_pins=False)
        profile['profile'] = eight.original.PROFILE
        result = normalized_contract(result)
    return result


_verify_tree = ast.parse(inspect.getsource(__reader_original.verify))
_changes = {'contract': 0, 'kind': 0}
for _node in ast.walk(_verify_tree):
    if isinstance(_node, ast.Compare) and ast.unparse(_node) == "baseline['metadata']['contract'] == candidate['metadata']['contract']":
        _node.comparators[0] = ast.parse("normalized_contract(candidate['metadata']['contract'])", mode='eval').body
        _changes['contract'] += 1
    elif isinstance(_node, ast.Constant) and _node.value == 'ROOT_actual_native_CURRENT_shared_MLP_stream_cycle_qualification_v1':
        _node.value = 'ROOT_actual_native_CURRENT_eight_async_cycle_qualification_v1'; _changes['kind'] += 1
require(_changes == {'contract': 1, 'kind': 1}, 'Only explicit execution-contract allowlist and new truthful result kind may change')
exec(compile(ast.fix_missing_locations(_verify_tree), __file__, 'exec'), globals())
_eight_verify_core = verify


def verify(inputs):
    result = _eight_verify_core(inputs)
    complete = checked(inputs['candidate']['arm_complete'])
    candidate = checked(checked(complete['update_closure'])['manifest'])
    result['candidate_eight_async_execution'] = candidate['eight_async_execution']
    result['same_original_CORE_numerics_raw_gates_preserved'] = True
    result['new_eight_async_full_cycle_qualification_scope'] = 'ONLY actual P4/group5 max8534 under declared COMMON and unchanged budgets'
    result['universal_hardware_optimum_qualified'] = False
    result['90percent_hardware_reference_qualified'] = False
    return result


if __name__ == '__main__': main()
