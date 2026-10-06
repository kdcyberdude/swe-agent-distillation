"""Unchanged V1 fresh mechanics with the complete additive source packet."""
from types import FunctionType
import native_CURRENT_shared_MLP_stream_fresh_restore_worker_v1 as _fresh_source_v2

globals().update({name:value for name,value in vars(_fresh_source_v2).items() if not name.startswith('__')})
for _name,_value in vars(_fresh_source_v2).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(_fresh_source_v2):
        _bound=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _bound.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_bound
RESTORE_PACKET=current.LAB/'reports/native_CURRENT_shared_MLP_stream_fresh_v2_CPU_candidate.json'

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    run(parser.parse_args().manifest)
