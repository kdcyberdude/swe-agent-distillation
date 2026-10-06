"""Treat only the exact closure helper as source; three proof refs remain JSON."""
from types import FunctionType,SimpleNamespace
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v3 as __parent_source

globals().update({name:value for name,value in vars(__parent_source).items() if not name.startswith('__')})
for _name,_value in vars(__parent_source).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__parent_source):
        _bound=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _bound.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_bound

PARENT_PACKET=G/'reports/native_CURRENT_shared_MLP_stream_parent_v4_CPU_readiness.json'


def candidate_source_gate(manifest):
    helper_ref=c.checked(Path(manifest['original_CURRENT_baseline_closure']['path']),
        manifest['original_CURRENT_baseline_closure']['sha256'])['closure_helper']
    def proof_checked(path,digest):
        if Path(path)==Path(helper_ref['path']):
            c.require(digest==helper_ref['sha256'] and p.sha(path)==digest,'Exact closure helper source SHA required')
            return None
        return c.checked(path,digest)
    namespace={**__parent_source.candidate_source_gate.__globals__,
        'c':SimpleNamespace(checked=proof_checked,require=c.require)}
    return FunctionType(__parent_source.candidate_source_gate.__code__,namespace)(manifest)

if __name__=='__main__':main()
