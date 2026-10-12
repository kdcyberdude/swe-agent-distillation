"""Default-off CPU source predicates and integer mask audit; no training imports."""
import ast,hashlib,json,os
from pathlib import Path
from typing import Callable
SITE=Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages')

def CPU_source_proof():
    assert os.sched_getaffinity(0)=={44}
    sdpa=SITE/'transformers/integrations/sdpa_attention.py';masks=SITE/'transformers/masking_utils.py'
    def selected(path,names):
        nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert {n.name for n in nodes}==set(names)
        for node in nodes:
            for argument in node.args.args+node.args.kwonlyargs:argument.annotation=None
            node.returns=None
        return ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[]))
    scope=dict(_is_torch_xpu_available=False,_is_torch_greater_or_equal_than_2_5=True)
    exec(compile(selected(sdpa,['use_gqa_in_sdpa']),str(sdpa),'exec'),scope)
    assert scope['use_gqa_in_sdpa'](None,None) is True and scope['use_gqa_in_sdpa'](object(),None) is False
    scope=dict(Callable=Callable)
    exec(compile(selected(masks,['causal_mask_function','sliding_window_overlay']),str(masks),'exec'),scope)
    full=scope['causal_mask_function'];local=scope['sliding_window_overlay'](512)
    assert full(0,0,10,10) and not full(0,0,10,11)
    assert full(0,0,520,9) and local(0,0,520,9) and not local(0,0,520,8)
    cached=[[full(0,0,32+q,k) and 4<=k<92 for k in range(96)] for q in range(64)]
    assert sum(cached[0])==29 and sum(cached[-1])==88
    slide=[[full(0,0,504+q,k) and local(0,0,504+q,k) for k in range(520)] for q in range(16)]
    assert sum(slide[0])==505 and sum(slide[-1])==512
    cutlass=ast.parse((SITE/'xformers/ops/fmha/cutlass.py').read_text())
    fw=next(n for n in cutlass.body if isinstance(n,ast.ClassDef) and n.name=='FwOp')
    bw=next(n for n in cutlass.body if isinstance(n,ast.ClassDef) and n.name=='BwOp')
    def field(node,name):
        return next(n.value for n in node.body if isinstance(n,(ast.Assign,ast.AnnAssign)) and any(isinstance(t,ast.Name) and t.id==name for t in (n.targets if isinstance(n,ast.Assign) else [n.target])))
    assert ast.literal_eval(field(fw,'CUDA_MAXIMUM_COMPUTE_CAPABILITY'))==(9,0)
    assert ast.literal_eval(field(fw,'SUPPORTED_MAX_K'))==65536
    assert ast.unparse(field(bw,'CUDA_MAXIMUM_COMPUTE_CAPABILITY'))=='FwOp.CUDA_MAXIMUM_COMPUTE_CAPABILITY'
    assert not any(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SUPPORTS_BMGHK' for t in n.targets) for n in bw.body)
    common=ast.parse((SITE/'xformers/ops/fmha/common.py').read_text());base=next(n for n in common.body if isinstance(n,ast.ClassDef) and n.name=='AttentionOpBase')
    assert ast.literal_eval(field(base,'SUPPORTS_BMGHK')) is False
    size=1*8*32070*32070*4;rounded=((size+2**21-1)//2**21)*2**21
    assert rounded==32912703488
    return dict(passed=True,CPU_only=True,actual_HF_GQA_mask_none_predicate=True,actual_TF_causal_and_window_predicates=True,
        source_CPP_xformers_MAX_SM90=True,xformers_BW5D_GQA_default_false=True,
        S32070_B1_H8_FP32_score_bytes=size,round_2MiB_bytes=rounded,
        OOM_rounded_size_agrees=True,OOM_backend_or_mask_proved=False,
        actual_GPU_or_framework_imports=False,actual_numerical_or_memory_evaluation=False)
if __name__=='__main__':
    print('{"default_off":true,"GPU_framework_Docker_calls":0,"dispatch_allowed":false}')
