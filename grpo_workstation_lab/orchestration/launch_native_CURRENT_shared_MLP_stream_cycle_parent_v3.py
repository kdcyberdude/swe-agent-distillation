"""Explicit candidate audit-provenance glue; immutable690 numeric core unchanged."""
from types import FunctionType
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v2 as __parent_source

globals().update({name:value for name,value in vars(__parent_source).items() if not name.startswith('__')})
for _name,_value in vars(__parent_source).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__parent_source):
        _bound=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _bound.__kwdefaults__=_value.__kwdefaults__; globals()[_name]=_bound

PARENT_PACKET=G/'reports/native_CURRENT_shared_MLP_stream_parent_v3_CPU_readiness.json'
_v2_build=build
_original_cpu_ready=cpu_ready


def cpu_ready(spec):
    ready=_original_cpu_ready(spec)
    if spec['controlled_arm']=='candidate':
        import native_CURRENT_candidate_audit_provenance_gate_v1 as sidecar
        ready['runtime_contract']=sidecar.augment_runtime_contract(ready['runtime_contract'],spec['controlled_manifest'])
    return ready


def build(args):
    global LEARNER
    LEARNER=G/('adapters/native_CURRENT_shared_MLP_stream_update_v2.py'
        if args.controlled_arm=='candidate' else 'adapters/native_CURRENT_shared_MLP_stream_update_v1.py')
    manifest,ready=_v2_build(args)
    if manifest is not None and args.controlled_arm=='candidate':
        import native_CURRENT_candidate_audit_provenance_gate_v1 as sidecar
        checked=sidecar.source_gate(manifest)
        manifest['source_sha256'].update(checked['source_sha256'])
    return manifest,ready

if __name__=='__main__': main()
