"""ROOT-only exact local binding of the original two-stream natural closure."""
import root_close_actual_V8_global8767_two_stream_v1 as source_local_stream_closure
from types import FunctionType

globals().update({name: value for name, value in vars(source_local_stream_closure).items() if not name.startswith('__')})
IDENT = 'V8LOCAL8767TWOSTREAM5090V1'
PACKET_SHA = '2af9c1f31aafc5b99c72439b163b1013a573dc898a7568fa325639f81544cf94'
ROOT_CHECK_SHA = 'dcb343912b2fd1cb35e739054373ce0eaa7ff66d8adef5b072fd53c925b06bd3'
CASE = {'rank': 0, 'layer_type': 'sliding_attention', 'length': 8767,
        'query_heads': 32, 'kv_heads': 16, 'dimension': 256, 'window': 1024}
EXPECTED_OWNER = None
for _name, _function in tuple(vars(source_local_stream_closure).items()):
    if isinstance(_function, FunctionType) and _function.__globals__ is vars(source_local_stream_closure):
        _constants = tuple(value.replace('V8_global8767_two_stream_', 'V8_local8767_two_stream_')
            if isinstance(value, str) else value for value in _function.__code__.co_consts)
        globals()[_name] = FunctionType(_function.__code__.replace(co_consts=_constants), globals(),
            _function.__name__, _function.__defaults__, _function.__closure__)
close = FunctionType(source_local_stream_closure.close.__code__, {**source_local_stream_closure.close.__globals__, **globals()})

if __name__ == '__main__': main()
