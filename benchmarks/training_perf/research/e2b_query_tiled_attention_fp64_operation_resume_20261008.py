"""Default-off F64 tiled accuracy control using exact retained BF16 cases/references."""
import argparse
import ast
import json
import os
from pathlib import Path
import types
import e2b_query_tiled_attention_operation_resume_20261008 as original
import e2b_query_tiled_KV_partials_operation_resume_20261008 as fixtures

HERE=Path(__file__).resolve().parent
WORKER=Path(__file__).resolve();KERNEL=HERE/'e2b_query_tiled_attention_fp64_resume_20261008.py'
CASES,POLICY,UUID=original.CASES,original.POLICY,original.UUID
require,sha,replace=original.require,original.sha,fixtures.replace
OLD_RESULT,OLD_RESULT_SHA=fixtures.OLD_RESULT,fixtures.OLD_RESULT_SHA
prior=fixtures.prior
ARMS=('fp64_candidate','fp64_candidate_repeat')


def source():
    raw=Path(original.__file__).read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    code=ast.get_source_segment(raw,node)
    code=replace(code,"plan=json.loads(plan_path.read_text());admit(plan,os.environ,os.sched_getaffinity(0))",
                 "plan=json.loads(plan_path.read_text());admit(plan,os.environ,os.sched_getaffinity(0));prior_cases=prior(plan)")
    code=replace(code,'import e2b_query_tiled_attention_resume_20261008 as tiled',
                 'import e2b_query_tiled_attention_fp64_resume_20261008 as tiled')
    begin=code.index('        for case_index,(name,tokens,dim,window) in enumerate(CASES):')
    end=code.index('            tensors={key:value.detach().contiguous().cpu()',begin)
    code=replace(code,code[begin:end],"""        for case_index,(name,tokens,dim,window) in enumerate(CASES):
            from safetensors.torch import load_file
            retained=prior_cases[case_index];stored=load_file(retained['proof']['path'],device='cpu')
            q,k,v,incoming,mask=[stored['input.'+key].to(device='cuda') for key in ('Q','K','V','gY','mask')]
""")
    code=replace(code,"[('native',native.attention_forward),('candidate',tiled.attention_forward),('candidate_repeat',tiled.attention_forward)]",
                 "[('fp64_candidate',tiled.attention_forward),('fp64_candidate_repeat',tiled.attention_forward)]")
    begin=code.index('            leaves=[x.double().detach().requires_grad_()')
    end=code.index('            proof=output/(name',begin)
    code=replace(code,code[begin:end],'')
    code=replace(code,'            del leaves,scores,probabilities,y,gradients,q,k,v,incoming,mask,tensors,rows,cols,allowed',
                 '            del q,k,v,incoming,mask,tensors,stored')
    code=replace(code,"'reference_arithmetic':'F64_full_row_QK_softmax_AV_autograd_shared_GQA8'",
                 "'original_represented_proof':retained['proof'],\n                'reference_arithmetic':'Reuse pinned original full-row F64 reference; no new full-reference contraction'")
    code=replace(code,"'schema':'e2b_query_tiled_attention_operation_v1'","'schema':'e2b_query_tiled_attention_fp64_operation_v1'")
    code=replace(code,"write(output/'tiled-attention-operation.json',result)","write(output/'fp64-tiled-attention-operation.json',result)")
    return code


def run(plan,output):
    scope={**vars(original),'__file__':str(WORKER),'KERNEL':KERNEL,'prior':prior}
    scope['admit']=types.FunctionType(original.admit.__code__,scope,original.admit.__name__,original.admit.__defaults__)
    exec(compile(source(),__file__+':retained-inputs-original-resource-envelope','exec'),scope)
    return scope['run'](plan,output)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true')
    p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}');return
    require(a.plan and a.output,'Exact root plan/fresh output required');run(a.plan,a.output)

if __name__=='__main__':main()
