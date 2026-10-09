"""Default-off same-input native/tiled expanded-FP32 partial diagnostic; no new reference or timing."""
import argparse
import ast
import copy
import json
import os
from pathlib import Path
import types
import e2b_query_tiled_attention_operation_resume_20261008 as original

HERE=Path(__file__).resolve().parent
WORKER=Path(__file__).resolve();KERNEL=original.KERNEL;CASES=original.CASES;POLICY=original.POLICY;UUID=original.UUID
require,sha=original.require,original.sha
OLD_RESULT=HERE/'e2b-query-tiled-attention-readout-resume-20261008-result-v1.json'
OLD_RESULT_SHA='3eeff590c22e6a953b4203f215dbc5ccbeb1b745a346392f52c609ad8f2f4b12'
TARGETS=[{'case':'local1025','output':'gV','key':78,'feature':80},
         {'case':'global1025','output':'gK','key':46,'feature':38}]


def replace(code,before,after):
    require(code.count(before)==1,'Unique same-input source seam changed: '+before[:70])
    return code.replace(before,after)


def prior(plan):
    require(sha(OLD_RESULT)==OLD_RESULT_SHA,'Original strict failure/readout changed')
    binding=plan['original_operation'];earned=json.loads(OLD_RESULT.read_text())
    require(binding==earned['operation'],'Exact earned original operation required')
    job=Path(binding['job']);receipt=json.loads((job/'receipt.json').read_text())
    require(receipt['exit_code']==0 and not receipt['timed_out'] and not receipt.get('resource_violation'),'Original completed operation receipt required')
    runtime_path=job/'worker/tiled-attention-operation.json'
    require(sha(runtime_path)==plan['original_runtime']['sha256'] and str(runtime_path)==plan['original_runtime']['path'],
            'Original runtime source binding differs')
    runtime=json.loads(runtime_path.read_text())
    require(runtime['schema']=='e2b_query_tiled_attention_operation_v1' and runtime['completed'] is True
            and runtime['kernel_sha256']==sha(KERNEL) and len(runtime['cases'])==4,'Original actual math/cases required')
    for stage,case in zip(runtime['cases'],CASES):
        require([stage['case'],stage['tokens'],stage['head_dim'],stage['window']]==case
                and sha(stage['proof']['path'])==stage['proof']['sha256'],'Retained full case/proof changed')
    return runtime['cases']


def source():
    raw=Path(original.__file__).read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    code=ast.get_source_segment(raw,node)
    code=replace(code,"plan=json.loads(plan_path.read_text());admit(plan,os.environ,os.sched_getaffinity(0))",
                 "plan=json.loads(plan_path.read_text());admit(plan,os.environ,os.sched_getaffinity(0));prior_cases=prior(plan)")
    begin=code.index("        for case_index,(name,tokens,dim,window) in enumerate(CASES):")
    end=code.index('            tensors={key:value.detach().contiguous().cpu()',begin)
    generated=code[begin:end]
    retained="""        for case_index,(name,tokens,dim,window) in enumerate(CASES):
            from safetensors.torch import load_file
            retained=prior_cases[case_index];stored=load_file(retained['proof']['path'],device='cpu')
            q,k,v,incoming,mask=[stored['input.'+key].to(device='cuda') for key in ('Q','K','V','gY','mask')]
"""
    code=replace(code,generated,retained)
    begin=code.index('            tensors={key:value.detach().contiguous().cpu()')
    end=code.index('            arm_ledgers={}',begin)
    code=replace(code,code[begin:end],'            tensors={};partial_ledgers={}\n')
    before="""                y,_=function(SimpleNamespace(num_key_value_groups=8,layer_idx=0),*leaves,mask,
                             dropout=0.,scaling=1.,softcap=None,sliding_window=window)
                gradients=torch.autograd.grad(y,leaves,grad_outputs=incoming)
"""
    after="""                with observe(tokens,dim) as capture:
                    y,_=function(SimpleNamespace(num_key_value_groups=8,layer_idx=0),*leaves,mask,
                                 dropout=0.,scaling=1.,softcap=None,sliding_window=window)
                    gradients=torch.autograd.grad(y,leaves,grad_outputs=incoming)
                partial_ledgers[arm]={'calls':capture.calls,'callbacks':capture.callbacks,
                    'original_repeat_kv_restored':capture.original_repeat_kv_restored}
                tensors.update({arm+'.'+key:value for key,value in capture.partials.items()})
"""
    code=replace(code,before,after)
    begin=code.index('            leaves=[x.double().detach().requires_grad_()')
    end=code.index('            proof=output/(name',begin)
    code=replace(code,code[begin:end],'')
    code=replace(code,"'dtype':'F64' if value.dtype==torch.float64 else 'BF16'","'dtype':'F32' if value.dtype==torch.float32 else 'BF16'")
    code=replace(code,'            del leaves,scores,probabilities,y,gradients,q,k,v,incoming,mask,tensors,rows,cols,allowed',
                 '            del q,k,v,incoming,mask,tensors,stored,capture')
    code=replace(code,"'reference_arithmetic':'F64_full_row_QK_softmax_AV_autograd_shared_GQA8'",
                 "'original_represented_proof':retained['proof'],'partial_observer_ledgers':partial_ledgers,\n                'reference_arithmetic':'Reuse unchanged pinned original full-row F64 references; no new contraction'")
    code=replace(code,"'schema':'e2b_query_tiled_attention_operation_v1'","'schema':'e2b_query_tiled_shared_KV_partials_operation_v1'")
    code=replace(code,"write(output/'tiled-attention-operation.json',result)","write(output/'shared-KV-partials-operation.json',result)")
    return code


def run(plan,output):
    from e2b_query_tiled_KV_partials_resume_20261008 import observe
    scope={**vars(original),'__file__':str(WORKER),'prior':prior,'observe':observe}
    # Same original pre-framework resource/source admission; own executable identity is bound explicitly.
    scope['admit']=types.FunctionType(original.admit.__code__,scope,original.admit.__name__,original.admit.__defaults__)
    exec(compile(source(),__file__+':unchanged-native-tiled-body-passive-partials','exec'),scope)
    return scope['run'](plan,output)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);a=parser.parse_args()
    if not a.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}');return
    require(a.plan and a.output,'Exact root plan/fresh output required');run(a.plan,a.output)

if __name__=='__main__':main()
