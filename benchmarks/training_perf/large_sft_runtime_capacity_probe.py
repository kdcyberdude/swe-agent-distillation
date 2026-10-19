"""Retain bounded-codec all-bit/actual/overflow proofs and inspect kernel reuse."""
import argparse
import json
import os
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_bounded_lossless_probe as parent
    from . import large_sft_runtime_capacity_lossless as candidate
except ImportError:
    import large_sft_bounded_lossless_probe as parent
    import large_sft_runtime_capacity_lossless as candidate

original=FunctionType(parent.run.__code__,{**parent.run.__globals__,'candidate':candidate},'run')


def run(plan,output):
    original(plan,output)
    import torch
    rank=int(os.environ['LOCAL_RANK']);path=output/f'rank{rank}/result.json'
    report=json.loads(path.read_text());assert report['passed']
    kernel=candidate.kernels().pack
    before=len(kernel.device_caches[rank][0]);assert before==3,'Only65536/fullpacket/naturaltail N variants expected'
    value=torch.zeros(65536,device=rank,dtype=torch.bfloat16)
    tested=[0,1,16,31,32,64,511,512]
    for capacity in tested:
        group=candidate.Group(torch,value.device);packed,meta=group.encode(value,capacity);group.check()
        actual=candidate.decode(torch,packed,meta)
        assert torch.equal(actual.view(torch.int16),value.view(torch.int16))
        del group,packed,meta,actual
    torch.cuda.synchronize(rank)
    after=len(kernel.device_caches[rank][0]);assert after==before,'Capacity value/alignment created a new compiled variant'
    report.update(runtime_capacity_values=tested,compiled_pack_variants_before=before,compiled_pack_variants_after=after,
        capacity_value_and_alignment_specialization_disabled=True,all_original_masked_write_and_overflow_guards_retained=True,
        scope=__doc__,model_integrated=False,MFU_qualified=False,training_quality_qualified=False)
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
