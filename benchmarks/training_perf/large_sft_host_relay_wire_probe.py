"""Original two-pass packet/delay/expandable-buffer proof using a CPU byte relay."""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_expandable_wire_probe as parent
    from . import large_sft_host_relay_wire as transport
except ImportError:
    import large_sft_expandable_wire_probe as parent
    import large_sft_host_relay_wire as transport

run=FunctionType(parent.run.__code__,{**parent.run.__globals__,
    'transport':SimpleNamespace(Runtime=transport.Runtime),'__doc__':__doc__},'run')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
