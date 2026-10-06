"""CPU-only mixed-connections sensor ledger; wait for both sealed closures."""
from types import CodeType, FunctionType
import ROOT_CURRENT_outer_MLP_selected_GPU_activity_cost_CPU_v1 as previous

globals().update({name: value for name, value in vars(previous).items() if not name.startswith('__')})
import ROOT_CURRENT_outer_MLP_selected_GPU_activity_cost_CPU_v1 as previous
require(sha(previous.__file__) == 'fc02957415bf24597234c1b443bf899d95f6edb8a038aee3f08c3207e0d9ad9d',
        'Exact reviewed closed-observer cost reader required')
ARTIFACT = LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTCONNECTIONSOUTERMLP1'
ACTIVITY = ARTIFACT / 'ROOT_passive_selected_activity_v1.jsonl'
OBSERVER_CLOSURE = ARTIFACT / 'ROOT_passive_selected_activity_closed_v1.json'
CLOSURE = ARTIFACT / 'root_actual_complete_update_export_v1.json'
ANCHOR = LAB / 'reports/ROOT_actual_CURRENT_connections_outer_MLP_phase_start_anchor_v1.json'
ANCHOR_SHA = '9ad7e37fe3ba8c7300bf9ed088686fa80e545b1062a8e660753fd54965aa975c'
require(sha(ANCHOR) == ANCHOR_SHA, 'Exact captured connections pre-recipe anchor changed')
_anchor = load(ANCHOR)
require(_anchor['kind'] == 'ROOT_actual_CURRENT_connections_outer_MLP_pre_recipe_charged_clock_anchor_v1'
        and type(_anchor['time_ns']) is type(_anchor['monotonic_ns']) is int
        and abs(seconds(_anchor['UTC']) - _anchor['time_ns'] / 1e9) <= .001,
        'Actual paired pre-recipe clock anchor required')
CONSERVATIVE_START = _anchor['UTC']  # Reused argument name; final report labels exact captured anchor.
OUTPUT = LAB / 'reports/ROOT_CURRENT_connections_outer_MLP_selected_GPU_activity_cost_CPU_v1.json'
MARKDOWN = OUTPUT.with_suffix('.md')

_bindings = {
    'RESUMNATIVEK6UPDATECURRENTOUTERMLP1': ARTIFACT.name,
    'ROOT_CURRENT_outer_MLP_selected_GPU_activity_cost_CPU_v1': OUTPUT.stem,
    '2026-10-05T22:44:13.541506+00:00': CONSERVATIVE_START,
    'ROOT_actual_CURRENT_outer_MLP_pre_recipe_charged_clock_anchor_v1': _anchor['kind'],
    '# CURRENT outer-MLP selected GPU activity and cost': '# CURRENT mixed-connections outer-MLP selected GPU activity and cost',
    'Exact outer artifact/anchor/output bindings required': 'Exact connections artifact/anchor/output bindings required',
}


def bound_code(code):
    return code.replace(co_consts=tuple(bound_code(value) if isinstance(value, CodeType)
        else _bindings.get(value, value) if isinstance(value, str) else value for value in code.co_consts))


def bind(function):
    value = FunctionType(bound_code(function.__code__), globals(), function.__name__,
                         function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


# Statistical code, closure predicates and final sample access order unchanged.
_analyze = bind(previous._analyze)
validate_observer = bind(previous.validate_observer)
analyze = bind(previous.analyze)
self_check = bind(previous.self_check)
main = bind(previous.main)


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
