"""ROOT-only exact local binding of the original four-stream natural closure."""
import root_close_actual_V8_global8767_four_stream_v2 as source_local_stream_closure
from types import FunctionType

globals().update({name: value for name, value in vars(source_local_stream_closure).items() if not name.startswith('__')})
IDENT = 'V8LOCAL8767FOURSTREAM5090V2'
PACKET_SHA = '92a064e84ea55e421b2c237b5ce89590f5dd2ff82c124bfcfa2f31f906d4c7cd'
ROOT_CHECK_SHA = 'd94be62e6a7fb308e1a9f284566e77a4e43a6e648c648afbf1e4616119fd9310'
CASE = {'rank': 0, 'layer_type': 'sliding_attention', 'length': 8767,
        'query_heads': 32, 'kv_heads': 16, 'dimension': 256, 'window': 1024}
EXPECTED_OWNER = None
for _name, _function in tuple(vars(source_local_stream_closure).items()):
    if isinstance(_function, FunctionType) and _function.__globals__ is vars(source_local_stream_closure):
        _constants = tuple(value.replace('V8_global8767_four_stream_', 'V8_local8767_four_stream_')
            if isinstance(value, str) else value for value in _function.__code__.co_consts)
        globals()[_name] = FunctionType(_function.__code__.replace(co_consts=_constants), globals(),
            _function.__name__, _function.__defaults__, _function.__closure__)
close = FunctionType(source_local_stream_closure.close.__code__, {**source_local_stream_closure.close.__globals__, **globals()})

if __name__ == '__main__': main()
