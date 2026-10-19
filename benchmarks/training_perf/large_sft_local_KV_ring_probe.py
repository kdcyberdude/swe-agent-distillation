"""Native natural32212 local attention bytes with two-block K/V and Q/dO.

Full reference fixtures remain allocated in this operation proof. Restore
ring K/V from those fixtures before each backward block. This proves native
addressing and ownership, not decoder lookahead, full-stage capacity or MFU.
"""
import argparse
import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_local_KV_ring as candidate
    from . import large_sft_local_token_stream_probe as parent
except ImportError:
    import large_sft_local_KV_ring as candidate
    import large_sft_local_token_stream_probe as parent


def operation_source():
    return candidate.parent.replace(inspect.getsource(parent.operation),[
        ("schema='large_sft_local_token_stream_bytes_v1'","schema='large_sft_local_KV_ring_bytes_v1'",1),
        ('published=[torch.equal(a.view(torch.int16),b.view(torch.int16)) for a,b in ((frame.k,k),(frame.v,v))]',
         'base=max(0,((total-1)//1024)*1024-1024)\n    last_keys,last_values=frame.window(base,total)\n'
         '    published=[torch.equal(a.view(torch.int16),b.view(torch.int16)) for a,b in ((last_keys,k[:,:,base:]),(last_values,v[:,:,base:]))]',1),
        ('            outputs=frame.backward(q[:,:,start:end],incoming[:,start:end],start)',
         '            frame.restore(k,v,start)\n            outputs=frame.backward(q[:,:,start:end],incoming[:,start:end],start)',1),
        ("report.update(complete=True,passed=True,operands_unmutated=True)",
         "report.update(complete=True,passed=True,operands_unmutated=True,KV_ring_resident_bytes=frame.k.numel()*4,\n"
         "        native_full_KV_bytes=k.numel()*4,full_reference_fixtures_still_allocated=True,decoder_lookahead_implemented=False)",1),
    ])


def run(plan,output):
    stream=SimpleNamespace(**{**vars(candidate.parent),'Frame':candidate.Frame,'forward_source':candidate.forward_source})
    namespace={**vars(parent),'stream':stream,'__doc__':__doc__}
    exec(compile(operation_source(),__file__+':ring_operation','exec'),namespace)
    worker=FunctionType(parent.setup.run.__code__,{**vars(parent.setup),'operation':namespace['operation']},'run')
    return worker(plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.base.read(args.plan),args.output)
