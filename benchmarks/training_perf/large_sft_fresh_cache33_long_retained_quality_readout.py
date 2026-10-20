"""Same longer native quality comparison, bound to the actual33-cache producer."""
import argparse,json
from pathlib import Path
from types import FunctionType
try:
    from . import large_sft_fresh_long_retained_quality_readout as parent
    from . import large_sft_fresh_cache33_sustained_readout as pilot_reader
except ImportError:
    import large_sft_fresh_long_retained_quality_readout as parent
    import large_sft_fresh_cache33_sustained_readout as pilot_reader
base=parent.base;quality=parent.quality;native=parent.native;native_reader=parent.native_reader;compare=parent.compare
closed=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'pilot_reader':pilot_reader,'__file__':__file__,'__doc__':__doc__},'closed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--native',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed,args.native),indent=2,allow_nan=False)+'\n')
