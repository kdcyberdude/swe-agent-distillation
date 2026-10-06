"""One held heterogeneous candidate; entire original long path before fast imports."""
from types import FunctionType
import native_CURRENT_outer_MLP_update_v1 as __entry_source

globals().update({name:value for name,value in vars(__entry_source).items() if not name.startswith('__')})
for _name in ('selection','run'):
    _fn=getattr(__entry_source,_name)
    _names=tuple({'native_CURRENT_outer_MLP_gate_v1':'native_CURRENT_connections_outer_MLP_gate_v1',
        'native_CURRENT_outer_MLP_runtime_v1':'native_CURRENT_connections_outer_MLP_runtime_v1'}.get(name,name) for name in _fn.__code__.co_names)
    _constants=tuple('controlled_CURRENT_all32_mixed_connections_outer_only_MLP' if value=='controlled_CURRENT_eight_async_outer_only_MLP'
        else value for value in _fn.__code__.co_consts)
    _result=FunctionType(_fn.__code__.replace(co_names=_names,co_consts=_constants),globals(),argdefs=_fn.__defaults__,closure=_fn.__closure__)
    _result.__kwdefaults__=_fn.__kwdefaults__;globals()[_name]=_result
main=FunctionType(__entry_source.main.__code__,{**__entry_source.main.__globals__,'run':run,'__doc__':__doc__},
    argdefs=__entry_source.main.__defaults__,closure=__entry_source.main.__closure__)
main.__kwdefaults__=__entry_source.main.__kwdefaults__
_configured_run=run
def run(args):
    selected=selection(args)
    if selected['changed_runtime_enabled'] and args.execute:
        if args.controlled_arm!='candidate' or args.runtime_manifest is None:
            raise ValueError('Exact candidate manifest required before any worker environment change')
        import native_CURRENT_connections_outer_MLP_configuration_v1 as configuration
        configuration.configure_worker(args.runtime_manifest)
    return _configured_run(args)
main=FunctionType(__entry_source.main.__code__,{**__entry_source.main.__globals__,'run':run,'__doc__':__doc__},
    argdefs=__entry_source.main.__defaults__,closure=__entry_source.main.__closure__)
main.__kwdefaults__=__entry_source.main.__kwdefaults__
if __name__=='__main__':main()
