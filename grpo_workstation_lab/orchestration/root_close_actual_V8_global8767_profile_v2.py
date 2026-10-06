"""ROOT-only V2 namespace binding of the original exact epoch closure."""
from types import FunctionType
import root_close_actual_V8_global8767_profile_v1 as source_global_closure

globals().update({name: value for name, value in vars(source_global_closure).items() if not name.startswith('__')})
IDENT = 'V8GLOBAL8767PROFILE5090V2'
PACKET_SHA = '29c3507f664f5bbce758ae74c9c10f2713a9df8cc017a3f2de0028b908a81d49'
ROOT_CHECK_SHA = 'cc78b25a704c2b514d3ea6f6820cf99703b7416f8a3d8b4f26cd94f859d0f8fc'
EXPECTED_OWNER = None


def bind_closure(source, namespace, scope):
    for name in ('immutable_inputs', 'classify', 'completed_links', 'profile_links', 'main'):
        function = getattr(source, name)
        namespace[name] = FunctionType(function.__code__, namespace,
            function.__name__, function.__defaults__, function.__closure__)
    function = source.immutable_inputs
    paths = {f'reports/V8_{scope}8767_profile_v1_CPU_candidate.json': f'reports/V8_{scope}8767_profile_v2_CPU_candidate.json',
             f'configs/V8_{scope}8767_profile_component_v1.json': f'configs/V8_{scope}8767_profile_component_v2.json',
             f'reports/V8_{scope}8767_profile_v1_ROOT_source_check.json': f'reports/V8_{scope}8767_profile_v2_ROOT_source_check.json'}
    require(sum(value in paths for value in function.__code__.co_consts if isinstance(value, str)) == 3,
            'Exact original three closure paths required')
    namespace['immutable_inputs'] = FunctionType(function.__code__.replace(co_consts=tuple(
        paths.get(value, value) if isinstance(value, str) else value for value in function.__code__.co_consts)),
        namespace, function.__name__, function.__defaults__, function.__closure__)
    function = source.close
    namespace['close'] = FunctionType(function.__code__, {**function.__globals__, **namespace},
        function.__name__, function.__defaults__, function.__closure__)
    # main writes EXPECTED_OWNER; its global namespace must be the live module.
    function = source.main
    namespace['main'] = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)


bind_closure(source_global_closure, globals(), 'global')

if __name__ == '__main__': main()
