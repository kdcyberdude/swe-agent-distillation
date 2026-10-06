"""Keep V1 natural closure and restore original rank/epoch/UUID binding gates."""
from types import FunctionType
import root_close_native_CURRENT_original_factory_fresh_v1 as _fresh_closure_source_v2

globals().update({name:value for name,value in vars(_fresh_closure_source_v2).items() if not name.startswith('__')})
for _name,_value in vars(_fresh_closure_source_v2).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(_fresh_closure_source_v2):
        _bound=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _bound.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_bound
_original_validate=validate_rank
_original_close=close
_epochs=set()


def validate_rank(rank,row,started,manifest,owner,metadata,manifest_sha):
    _original_validate(rank,row,started,manifest,owner,metadata,manifest_sha)
    require(row['worker_pid']==started['worker_pid'] and row['worker_start_ticks']==started['worker_start_ticks']
        and row['cuda_local_rank']==started['cuda_local_rank']==rank
        and row['uuid']==started['uuid']==manifest['resource_request']['gpu_uuids'][rank],
        'Original fresh rank, started worker epoch and physical GPU mapping required')
    epoch=(row['worker_pid'],row['worker_start_ticks'])
    require(epoch not in _epochs,'Six distinct original fresh worker epochs required')
    _epochs.add(epoch)


def close(artifact):
    _epochs.clear()
    return _original_close(artifact)

if __name__=='__main__':main()
