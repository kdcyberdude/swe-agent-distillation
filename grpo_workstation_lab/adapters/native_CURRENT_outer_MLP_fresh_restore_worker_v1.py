"""Original factory25 fresh restore; no checkpoint override or shared backward scope."""
from types import FunctionType
import native_CURRENT_eight_async_fresh_restore_worker_v1 as __worker_source

globals().update({name:value for name,value in vars(__worker_source).items() if not name.startswith('__')})
__fresh_original=vars(__worker_source)['__fresh_original']
import native_CURRENT_outer_MLP_runtime_v1 as current
import native_CURRENT_outer_MLP_gate_v1 as __eight_gate
RESTORE_PACKET=__eight_gate.PACKET
SOURCE_RECORD=current.PACKET
for _name,_value in vars(__worker_source).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__worker_source):
        globals()[_name]=current.bound(_value,globals())
_source_gate=__worker_source.restore_source_gate
_constants=tuple('outer_MLP_execution' if value=='eight_async_execution' else value
    for value in _source_gate.__code__.co_consts)
require(_source_gate.__code__.co_consts.count('eight_async_execution')==1,'Exact fresh source/review descriptor boundary required')
restore_source_gate=FunctionType(_source_gate.__code__.replace(co_consts=_constants),globals(),
    argdefs=_source_gate.__defaults__,closure=_source_gate.__closure__)
restore_source_gate.__kwdefaults__=_source_gate.__kwdefaults__

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    run(parser.parse_args().manifest)
