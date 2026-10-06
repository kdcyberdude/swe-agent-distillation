"""Additive namespace-only successor; preserve working ownership helper globals."""
from types import FunctionType
import V8_global8767_profile_component_v1 as source_global_profile

globals().update({name: value for name, value in vars(source_global_profile).items() if not name.startswith('__')})
IDENT = 'V8GLOBAL8767PROFILE5090V2'
UNIT = 'grpo-lab-v8global8767profile5090v2.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/V8_global8767_profile_component_v2.json'


def retained(function, overrides):
    return FunctionType(function.__code__, {**function.__globals__, **overrides},
                        function.__name__, function.__defaults__, function.__closure__)


def bind_namespace(source, namespace, old_port, new_port):
    for name, value in tuple(vars(source).items()):
        if isinstance(value, FunctionType) and value.__globals__ is vars(source):
            namespace[name] = FunctionType(value.__code__, namespace, value.__name__,
                                          value.__defaults__, value.__closure__)
    code = source.preflight.__code__
    shared.require(code.co_consts.count(old_port) == code.co_consts.count('--master-port=' + str(old_port)) == 1,
                   'Exact original profiler port boundaries required')
    constants = tuple(new_port if type(value) is int and value == old_port else
        '--master-port=' + str(new_port) if value == '--master-port=' + str(old_port) else value
        for value in code.co_consts)
    namespace['preflight'] = FunctionType(code.replace(co_consts=constants), namespace,
        source.preflight.__name__, source.preflight.__defaults__, source.preflight.__closure__)
    # These helpers inherit globals beyond vars(source), including require/read_json/digest.
    working = source.original
    namespace['require_memory'] = retained(working.require_memory, namespace)
    namespace['memory_snapshot'] = retained(working.memory_snapshot, namespace)
    namespace['execution_gate'] = retained(working.execution_gate, namespace)
    namespace['run'] = retained(source.control.run, {'_run': namespace['run_component']})


bind_namespace(source_global_profile, globals(), 29818, 29831)

if __name__ == '__main__': main()
