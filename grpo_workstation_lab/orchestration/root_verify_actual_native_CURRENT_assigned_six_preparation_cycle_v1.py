"""Original CURRENT raw/state/full-clock verifier plus validated six-writer startup."""
import ast
import copy
from types import FunctionType, SimpleNamespace
import root_verify_actual_native_CURRENT_connections_outer_MLP_cycle_v1 as _previous

globals().update({name: value for name, value in vars(_previous).items()
                  if not name.startswith('__')})
import native_CURRENT_assigned_six_preparation_runtime_v1 as assigned
import native_CURRENT_assigned_six_preparation_parent_support_v1 as support
for _name, _value in vars(_previous).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(_previous):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__,
                              _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound
__heterogeneous_reader_source = vars(_previous)['__heterogeneous_reader_source']
__outer_reader_source = vars(_previous)['__outer_reader_source']
__reader_original = vars(_previous)['__reader_original']
eight = SimpleNamespace(**{**vars(_previous.eight), 'IDENT': assigned.IDENT,
                            'source_gate': assigned.assigned_source_gate})
_candidate_close = LAB / 'orchestration/root_close_native_CURRENT_assigned_six_preparation_cycle_v1.py'
_candidate_fresh = LAB / 'orchestration/root_close_native_CURRENT_assigned_six_preparation_original_fresh_v1.py'


def load_arm(spec, arm, packet):
    if arm == 'baseline': return _eight_original_load_arm(spec, arm, packet)
    require(arm == 'candidate', 'Only original saved baseline and new assigned candidate admitted')
    routes = {'root_close_native_CURRENT_shared_MLP_stream_cycle_v1': _candidate_close.stem,
              'root_close_native_CURRENT_original_factory_fresh_v2': _candidate_fresh.stem}
    def import_bound(name): return __reader_original.importlib.import_module(routes.get(name, name))
    namespace = {**_eight_original_load_arm.__globals__,
        'CLOSE_HELPER': {'path': str(_candidate_close), 'sha256': sha(_candidate_close)},
        'FRESH_HELPER': {'path': str(_candidate_fresh), 'sha256': sha(_candidate_fresh)},
        'require_scope': eight.require_scope,
        'importlib': SimpleNamespace(import_module=import_bound)}
    result = FunctionType(_eight_original_load_arm.__code__, namespace,
                          argdefs=_eight_original_load_arm.__defaults__)(spec, arm, packet)
    eight.source_gate(result['manifest'])
    require(result['manifest']['id'] == assigned.IDENT
        and result['closure']['assigned_preparation_closed']
            == checked(result['closure']['terminal'])['assigned_preparation_closed'],
        'Exact new source-qualified startup and closed proof references required')
    return result


def semantic_runtime(runtime, arm):
    value = copy.deepcopy(runtime)
    profile = value['controlled_CURRENT_execution']
    if arm == 'candidate':
        descriptor = profile.pop('assigned_preparation')
        checked_descriptor = support.assigned_preparation_gate({'assigned_preparation': descriptor})
        require(checked_descriptor['descriptor'] == descriptor
                and checked_descriptor['POSTSEAL_single_parent_hash_authorized'] is True,
                'Only fully source-qualified preparation metadata may be normalized')
    else:
        require('assigned_preparation' not in profile, 'Original baseline has no assigned startup')
    return _previous.semantic_runtime(value, arm)


_assigned_verify_tree = copy.deepcopy(_previous._heterogeneous_verify_tree)
_changes = 0
for _node in ast.walk(_assigned_verify_tree):
    if isinstance(_node, ast.Constant) and _node.value == 'ROOT_actual_native_CURRENT_connections_outer_MLP_cycle_qualification_v1':
        _node.value = 'ROOT_actual_native_CURRENT_assigned_six_preparation_cycle_qualification_v1'
        _changes += 1
require(_changes == 1, 'Only truthful qualification namespace changes in raw/state/timing verifier')
exec(compile(ast.fix_missing_locations(_assigned_verify_tree), __file__, 'exec'), globals())
_assigned_verify_core = verify


def verify(inputs):
    result = _assigned_verify_core(inputs)
    complete = checked(inputs['candidate']['arm_complete'])
    closure = checked(complete['update_closure']); candidate = checked(closure['manifest'])
    result['candidate_assigned_preparation'] = candidate['assigned_preparation']
    result['assigned_preparation_closed'] = closure['assigned_preparation_closed']
    result['same_original_CORE_numerics_raw_gates_preserved'] = True
    result['new_full_cycle_qualification_scope'] = 'ONLY actual P4/group5 max8534, all32/mixed connections/outer MLP and six-writer startup; original full-long fallback unchanged'
    result['universal_hardware_optimum_qualified'] = False
    result['90percent_hardware_reference_qualified'] = False
    return result

if __name__ == '__main__': main()
