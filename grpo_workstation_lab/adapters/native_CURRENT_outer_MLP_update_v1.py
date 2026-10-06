"""Original whole long dispatch before any outer-MLP fast import."""
from types import FunctionType
import native_CURRENT_eight_async_update_v1 as __entry_source

globals().update({name:value for name,value in vars(__entry_source).items() if not name.startswith('__')})
for _name in ('selection','run'):
    _fn=getattr(__entry_source,_name)
    _names=tuple({'native_CURRENT_eight_async_gate_v1':'native_CURRENT_outer_MLP_gate_v1',
        'native_CURRENT_eight_async_runtime_v1':'native_CURRENT_outer_MLP_runtime_v1'}.get(name,name) for name in _fn.__code__.co_names)
    _constants=tuple('controlled_CURRENT_eight_async_outer_only_MLP' if value=='controlled_CURRENT_shared_MLP_eight_streams_cudaMallocAsync'
        else value for value in _fn.__code__.co_consts)
    _bound=FunctionType(_fn.__code__.replace(co_names=_names,co_consts=_constants),globals(),argdefs=_fn.__defaults__,closure=_fn.__closure__)
    _bound.__kwdefaults__=_fn.__kwdefaults__;globals()[_name]=_bound
main=FunctionType(__entry_source.main.__code__,{**__entry_source.main.__globals__,'run':run,'__doc__':__doc__},
    argdefs=__entry_source.main.__defaults__,closure=__entry_source.main.__closure__)
main.__kwdefaults__=__entry_source.main.__kwdefaults__
if __name__=='__main__':main()
