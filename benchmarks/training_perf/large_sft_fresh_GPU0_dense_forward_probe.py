"""Count v4 decode plus BF16 forward GEMM on the current GPU0 MLP geometries.

Seeded forward proxies, actual checkpoint weights and fixed full-coordinate
FP64/zero/basis/tail gates. Cached-dense timing is diagnostic only: retaining
all12 layers' BF16 MLP weights has no model-memory admission.
"""
import argparse,inspect,json
from pathlib import Path
try:
    from . import large_sft_fresh_GPU0_Marlin_forward_probe as parent
except ImportError:
    import large_sft_fresh_GPU0_Marlin_forward_probe as parent
ROWS=parent.ROWS;MODES=parent.MODES;POLICY=parent.POLICY;sha=parent.sha;read=parent.read


def validate(plan):
    parent.validate(plan)
    operation=plan['decode_v4_operation'];assert sha(operation['path'])==operation['sha256']
    proof=read(operation['path']);assert proof['complete'] and proof['passed'] and proof['all_decode_cost_gates_passed']
    tested=proof['tested_decoder_source'];assert plan['source_sha256'][tested['path']]==tested['sha256']==sha(tested['path'])
    assert plan['dense_cached_is_diagnostic_only'] and plan['mode1_includes_every_weight_decode']
    return plan


def summarize(cases):
    report=parent.summarize(cases)
    report['modes'][0]['implementation']='v4_decode_each_call_plus_BF16_GEMM'
    report['modes'][1].update(implementation='cached_BF16_GEMM_diagnostic_only',shortlisted=False,whole_stage_BF16_cache_memory_admitted=False)
    report['passed']=report['modes'][0]['shortlisted']
    return {**report,'cached_dense_speed_alone_cannot_admit_model':True,'decode_cost_included_in_mode1':True}


def source():
    original=inspect.getsource(parent.run)
    seams=(
        ("    output=Path(output);output.mkdir(parents=True,exist_ok=False);began=time.monotonic()",
         "    import large_sft_marlin_weight_decode_v4 as decoder\n"
         "    indices=decoder.tables(torch,torch.device('cuda',0))\n"
         "    output=Path(output);output.mkdir(parents=True,exist_ok=False);began=time.monotonic()"),
        ("            locks=marlin.marlin_make_workspace_new(torch.device('cuda',0),max_blocks_per_sm=4)",
         "            decoded=decoder.decode(packed,scales,indices,n=n,k=k,group_n=n,offset=0)\n"
         "            assert torch.equal(decoded.view(torch.int16),weight.view(torch.int16)),'V4 whole grouped BF16 weights differ'\n"
         "            del decoded\n"
         "            locks=marlin.marlin_make_workspace_new(torch.device('cuda',0),max_blocks_per_sm=4)"),
        ("                native=ops.marlin_gemm(values,None,packed,None,scales,None,None,None,locks,scalar_types.uint4b8,m,n,k,use_atomic_add=False,use_fp32_reduce=True,is_zp_float=False)",
         "                operations['1']=lambda:torch.mm(values,decoder.decode(packed,scales,indices,n=n,k=k,group_n=n,offset=0).T,out=target)\n"
         "                operations['2']=lambda:torch.mm(values,weight.T,out=target)\n"
         "                native=ops.marlin_gemm(values,None,packed,None,scales,None,None,None,locks,scalar_types.uint4b8,m,n,k,use_atomic_add=False,use_fp32_reduce=True,is_zp_float=False)"))
    return parent.launch.transformed(original,seams)


scope={**vars(parent),'validate':validate,'summarize':summarize,'__doc__':__doc__}
exec(compile(source(),__file__+':decode_cost_and_fixed_forward_gates','exec'),scope)
run=scope['run']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(read(args.plan),args.output)
