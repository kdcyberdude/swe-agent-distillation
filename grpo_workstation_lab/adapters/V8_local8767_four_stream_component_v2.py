"""Exact local D256/window1024 binding of the original four-stream B/C/B test."""
import V8_global8767_four_stream_component_v2 as source_component
import V8_local8767_profile_component_v2 as source_local_namespace

globals().update({name: value for name, value in vars(source_component).items() if not name.startswith('__')})
IDENT = 'V8LOCAL8767FOURSTREAM5090V2'
UNIT = 'grpo-lab-v8local8767fourstream5090v2.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/V8_local8767_four_stream_component_v2.json'
CASE, SHAPES = source_local_namespace.CASE, source_local_namespace.SHAPES
CONTRACT = {**source_component.CONTRACT, 'cases': [CASE]}
source_local_namespace.bind_namespace(source_local_namespace, globals(), 29832, 29836)
preflight = FunctionType(preflight.__code__.replace(co_consts=tuple('--component' if value == '--profile' else value
    for value in preflight.__code__.co_consts)), globals())
execution_gate = retained(execution_gate, {'preflight': preflight})
run_component = FunctionType(source_component.run_component.__code__, globals())
run = retained(control.run, {'_run': run_component})
main = FunctionType(source_component.main.__code__, globals(), source_component.main.__name__,
                    source_component.main.__defaults__, source_component.main.__closure__)

if __name__ == '__main__': main()
