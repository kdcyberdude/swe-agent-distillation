"""Unchanged fresh parent plus the missing original restore source pin."""
from types import FunctionType
import launch_native_CURRENT_shared_MLP_stream_fresh_parent_v1 as _fresh_parent_source_v2

globals().update({name:value for name,value in vars(_fresh_parent_source_v2).items() if not name.startswith('__')})
for _name,_value in vars(_fresh_parent_source_v2).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(_fresh_parent_source_v2):
        _bound=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _bound.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_bound
import native_CURRENT_shared_MLP_stream_fresh_restore_worker_v2 as worker
WORKER=Path(worker.__file__)
PARENT_PACKET=worker.RESTORE_PACKET
_original_pins=source_pins


def source_pins():
    pins=_original_pins()
    for path in (Path(_fresh_parent_source_v2.__file__),Path(worker._fresh_source_v2.__file__),
        G/'adapters/resum_native_K6_restore_only_v2.py',
        G/'tests/test_native_CURRENT_shared_MLP_stream_fresh_v2.py'):
        pins[str(path.relative_to(R))]=p.sha(path)
    return dict(sorted(pins.items()))


_code=validate_manifest_without_writing.__code__
_count=sum(isinstance(value,str) and 'import native_CURRENT_shared_MLP_stream_fresh_restore_worker_v1 as restore' in value for value in _code.co_consts)
c.require(_count==1,'Exactly one fresh subprocess module binding required')
_code=_code.replace(co_consts=tuple(value.replace('import native_CURRENT_shared_MLP_stream_fresh_restore_worker_v1 as restore',
    'import native_CURRENT_shared_MLP_stream_fresh_restore_worker_v2 as restore') if isinstance(value,str) else value for value in _code.co_consts))
validate_manifest_without_writing=FunctionType(_code,globals())

if __name__=='__main__':main()
