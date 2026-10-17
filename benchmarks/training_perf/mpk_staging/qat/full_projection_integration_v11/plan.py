"""Exact selected128 projection plan; executable use requires native observation."""
import importlib.util,sys,hashlib,json
from pathlib import Path
p=Path(__file__).parent.parent/'native_cta_v10/contract.py';spec=importlib.util.spec_from_file_location('qat_native_contract_v11',p);native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
COMMIT='ced6857afa0ea7b2e3f0846a62e1394e90f15607'
def prepare(N,K,sms,shared_limit,observation=None,symbolic=False):
    b=native.binding(N,K,sms,shared_limit)
    if any(len(t['chunks'])>3 for t in b['tasks']):raise NotImplementedError('Native wholeCTA exceeds TaskDesc3outputs; no per-chunk callback substitution')
    if not symbolic:
        expected=dict(native_commit=COMMIT,N=N,K=K,M=1,sms=sms,shared_limit=shared_limit,threads=128,thread_N=b['config']['thread_N'],thread_K=b['config']['thread_K'],stages=4,group_size=32,A_dtype='BF16',scale_dtype='BF16',weight_type='U4B8',use_fp32_reduce=True,use_atomic_add=False,has_bias=False)
        if not isinstance(observation,dict) or any(observation.get(k)!=v for k,v in expected.items()):raise ValueError('Exact original native dispatch observation required; arbitrary/unobserved plans reject')
        for name in ('native_dispatch_capture_sha256','original_repacked_weight_sha256','original_permuted_scale_sha256'):
            value=observation.get(name)
            if type(value)is not str or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):raise ValueError('Pinned original input/dispatch provenance required')
    b['shared_limit']=shared_limit
    b['symbolic_only']=bool(symbolic);b['observation']=observation
    return b

def lower(mpk,plan,A,B,scales,output,partials,reduced):
    if plan['symbolic_only'] and not getattr(mpk,'_qat_symbolic_codegen_only',False):raise ValueError('Unobserved symbolic graph must never execute')
    # Recompute dispatch and all row ownership; never accept caller-edited DAG.
    expected=prepare(plan['N'],plan['K'],plan['config']['grid'],plan['shared_limit'],plan.get('observation'),plan['symbolic_only'])
    if plan!=expected:raise ValueError('Edited/arbitrary native projection plan')
    n=plan['config']['thread_N'];cap=16*n;rows=plan['partials']['shape'][0];tiles=plan['N']//n
    if partials.shape!=(rows,cap) or reduced.shape!=(tiles,cap):raise ValueError('Exact original FP32 fragment workspaces required')
    mpk._gemma31b_native_projection_bindings(A,B,scales,output,partials,reduced,plan['N'],plan['K'],rows,n)
    row_views={i:mpk.narrow(partials,0,i,1) for i in range(rows)}
    for task in plan['tasks']:
        params=[plan['N'],plan['K'],plan['config']['grid'],plan['shared_limit'],task['virtual_CTA'],n,plan['config']['thread_K'],len(task['chunks'])]
        mpk.gemma31b_native_CTA_layer(A,B,scales,output,[row_views[i] for i in task['output_rows']],params)
    for col,begin in enumerate(plan['tile_row_offsets']):
        end=plan['tile_row_offsets'][col+1] if col+1<tiles else rows
        original=mpk.narrow(partials,0,begin,end-begin);r=mpk.narrow(reduced,0,col,1)
        mpk.gemma31b_native_ordered_fp32_layer(original,r,n)
        mpk.gemma31b_native_BF16_epilogue_layer(r,mpk.narrow(output,1,col*n,n),n)
    return dict(Task133=len(plan['tasks']),Task132=tiles,Task134=tiles,symbolic_only=plan['symbolic_only'])
