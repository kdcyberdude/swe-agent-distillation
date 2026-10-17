"""Original useful-FLOP/energy/counter accounting for two-layer event units."""
import argparse
import inspect
import json
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_readout as parent
except ImportError:
    import large_sft_readout as parent


def validate_observer(*args):
    source=inspect.getsource(parent.validate_observer)
    before='for start in range(0, 60, 4) for phase in ("forward", "backward", "replay"))'
    assert source.count(before)==1 and source.count('f"large_native_layers_{start}_{start+3}"')==1
    source=source.replace(before,before.replace('60, 4','60, 2'),1)
    source=source.replace('f"large_native_layers_{start}_{start+3}"','f"large_native_layers_{start}_{start+1}"',1)
    assert source.count('45 + 2 * chunks')==2
    source=source.replace('45 + 2 * chunks','90 + 2 * chunks')
    namespace=dict(vars(parent));exec(compile(source,__file__+':validation','exec'),namespace)
    assert args[-1]['group_size']==2
    return namespace['validate_observer'](*args)


def analyze(job):
    manifest=parent.read(Path(job)/'job.json') if hasattr(parent,'read') else json.loads((Path(job)/'job.json').read_text())
    assert manifest['source_sha256'].get(str(Path(__file__).resolve()))==parent.sha(__file__)
    function=FunctionType(parent.analyze.__code__,{**vars(parent),'validate_observer':validate_observer},'analyze',parent.analyze.__defaults__)
    return function(job)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assert not args.output.exists()
    report=analyze(args.closed);args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print({k:report[k] for k in ('runtime_complete','failures')})
