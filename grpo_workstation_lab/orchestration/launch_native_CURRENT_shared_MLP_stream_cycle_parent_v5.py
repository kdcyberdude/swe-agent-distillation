"""Reuse working shared coordinator Python path in a fresh candidate namespace."""
from types import FunctionType
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v4 as __environment_source_v5

globals().update({name:value for name,value in vars(__environment_source_v5).items() if not name.startswith('__')})
# Preserve the V4 source-vs-JSON shim's private V3 binding when copying its globals.
__parent_source=vars(__environment_source_v5)['__parent_source']
for _name,_value in vars(__environment_source_v5).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__environment_source_v5):
        _bound=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _bound.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_bound

PARENT_PACKET=G/'reports/native_CURRENT_shared_MLP_stream_parent_v5_CPU_readiness.json'
IDENTITIES={**IDENTITIES,'candidate':('RESUMNATIVEK6UPDATECURRENTFAST2',29838)}
_environment_build=build
COORDINATOR_PYTHONPATH='PYTHONPATH='+str(R/'benchmarks/.venv/lib/python3.12/site-packages')


def build(args):
    manifest,ready=_environment_build(args)
    if manifest is not None and args.controlled_arm=='candidate':
        command=manifest['command'];boundary=command.index('/usr/bin/python3')
        c.require(not any(value.startswith('PYTHONPATH=') for value in command[:boundary]),
            'Exact original missing coordinator Python path seam required')
        command.insert(boundary,COORDINATOR_PYTHONPATH)
        c.require(command[command.index('/usr/bin/python3'):]==manifest['coordinator_command'],
            'Candidate coordinator/worker argv must remain unchanged')
    return manifest,ready

if __name__=='__main__':main()
