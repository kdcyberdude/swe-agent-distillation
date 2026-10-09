"""Small stdlib source/interface proof; it does not execute real autograd or CUDA."""
import ast
from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import ModuleType,SimpleNamespace as NS

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import e2b_sft_critical_path_av_cache_config_resume_20261008 as candidate
import e2b_sft_critical_path_av_cache_resume_20261008 as entry


def prove():
    checks=[]
    def check(value,name):
        if not value:raise AssertionError(name)
        checks.append(name)
    def rejects(fn,name):
        try:fn()
        except (ValueError,AssertionError):checks.append(name)
        else:raise AssertionError(name)
    source_path=HERE.parent/'selective_checkpointing.py';source=source_path.read_text()
    fork=candidate.fork_source(source)
    check(candidate.inverse_source(fork)==source,'four surgical source seams invert every original byte')
    check(len(candidate.PATCHES)==4,'exactly four original source seams')
    ast.parse(fork)
    original=ast.parse(source);changed=ast.parse(fork)
    selected=lambda tree:next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=='selected_mm')
    check(ast.dump(selected(original))==ast.dump(selected(changed)),'original MLP pointer selector AST unchanged')
    check('output.clone(' not in fork and 'output.to(' not in fork,'no output clone or cast added')
    checkpoint=(ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/utils/checkpoint.py').read_text()
    check('SelectiveCheckpointContext(is_recompute=False, op_output=out)' in checkpoint
        and 'tree_map(lambda x: _VersionWrapper(_detach_helper(x)), out)' in checkpoint,
        'pinned installed SAC stores original represented output after native call')
    check('func_storage[idx] = _CONSUMED' in checkpoint and 'return tree_map' in checkpoint,
        'pinned installed SAC consumes previously saved output')

    class Tensor:
        def __init__(self,shape,stride,dtype='BF16',device='cuda:0',pointer=0):
            self.shape=shape;self._stride=stride;self.dtype=dtype;self.device=device;self.ndim=len(shape);self.pointer=pointer
        def stride(self):return self._stride
        def numel(self):
            value=1
            for dim in self.shape:value*=dim
            return value
        def element_size(self):return 2
        def data_ptr(self):return self.pointer
    class Op:
        def __init__(self):self.calls=0;self.cached=None
        def __call__(self,*args,**kwargs):
            if self.cached is not None:return self.cached
            self.calls+=1
            return Tensor((8,args[0].shape[1],args[1].shape[-1]),(args[0].shape[1]*args[1].shape[-1],args[1].shape[-1],1))
    bmm,mm=Op(),Op();fake=ModuleType('torch');fake.bfloat16='BF16'
    fake.ops=NS(aten=NS(bmm=NS(default=bmm),mm=NS(default=mm)))
    fake.cuda=NS(get_device_properties=lambda _:NS(total_memory=32*2**30))
    def operands(tokens=7437,width=256):
        return Tensor((8,tokens,tokens),(tokens*tokens,tokens,1)),Tensor((8,tokens,width),(0,width,1))
    for tokens in (7169,7437,8192):
        for width in (256,512):check(candidate.selected_av(bmm,operands(tokens,width),fake),f'AV exact geometry T{tokens} D{width}')
    check(not candidate.selected_av(mm,operands(),fake),'MM never selected by AV extension')
    check(not candidate.selected_av(bmm,operands(7168),fake),'short unsupported length rejected')
    check(not candidate.selected_av(bmm,operands(8193),fake),'long unsupported length rejected')
    p,v=operands();v.dtype='F32';check(not candidate.selected_av(bmm,(p,v),fake),'FP32 output assumption rejected')
    p,v=operands();v.device='cuda:1';check(not candidate.selected_av(bmm,(p,v),fake),'cross-device operands rejected')
    p,v=operands();v._stride=(7437*256,256,1);check(not candidate.selected_av(bmm,(p,v),fake),'materialized KV-head layout rejected')
    p,v=operands();p._stride=(1,8,8*7437);check(not candidate.selected_av(bmm,(p,v),fake),'non-native probability layout rejected')
    check(not candidate.selected_av(bmm,(Tensor((8,7437,256),(256,2048,1)),Tensor((8,256,7437),(0,1,256))),fake),
        'QK transpose product excluded')
    check(not candidate.selected_av(bmm,(Tensor((8,7437,256),(256,2048,1)),Tensor((8,256,7437),(256*7437,7437,1))),fake),
        'dP product excluded; backward products also outside checkpoint-forward context')

    class Mode:
        def __enter__(self):return self
        def __exit__(self,*_):return False
    class Cache(Mode):pass
    policies=[]
    def create(policy):policies.append(policy);return Mode(),Cache()
    utils=ModuleType('torch.utils');cp=ModuleType('torch.utils.checkpoint');dispatch=ModuleType('torch.utils._python_dispatch')
    cp.CheckpointPolicy=NS(MUST_SAVE='SAVE',PREFER_RECOMPUTE='RECOMPUTE');cp.create_selective_checkpoint_contexts=create
    dispatch.TorchDispatchMode=Mode
    modules={'torch':fake,'torch.utils':utils,'torch.utils.checkpoint':cp,'torch.utils._python_dispatch':dispatch}
    saved={key:sys.modules.get(key) for key in modules};sys.modules.update(modules)
    try:
        layers=[]
        for i in range(35):
            mlp=NS(intermediate_size=6144 if i<15 else 12288)
            for j,name in enumerate(('gate_proj','up_proj','down_proj')):setattr(mlp,name,NS(weight=Tensor((1,1),(1,1),pointer=3*i+j+1)))
            layers.append(NS(mlp=mlp))
        text=NS(layers=layers,config=NS(intermediate_size=6144),parameters=lambda:iter([Tensor((1,),(1,))]))
        contexts,metadata=candidate.configure(text,'mlp_window_capacity',source_path,hashlib.sha256(source.encode()).hexdigest())
        contexts();policy=policies[-1];p,v=operands();output=Tensor((8,7437,256),(7437*256,256,1))
        check(policy(NS(is_recompute=False,op_output=output),bmm,p,v)=='SAVE','only represented forward AV output gets MUST_SAVE')
        check(metadata['attention_av_cache']['counts']['saved_output_bytes']==8*7437*256*2,'BF16 output byte count exact')
        check(metadata['counts']==dict(saved_calls=0,reused_calls=0,saved_output_bytes=0,avoided_matrix_flops=0),
            'AV cache does not modify original MLP counts')
        replay=next(cell.cell_contents for cell in contexts.__closure__ if isinstance(cell.cell_contents,type) and cell.cell_contents.__name__=='ReplayObserver')()
        bmm.cached=output
        check(replay.__torch_dispatch__(bmm,(),(p,v)) is output,'replay delegates same operation/cached output object without transformation')
        check(metadata['attention_av_cache']['counts']['reused_calls']==1
            and metadata['attention_av_cache']['counts']['avoided_matrix_flops']==2*8*7437**2*256,'separate AV replay count/work exact')
        a=Tensor((7437,1536),(1536,1));w=Tensor((1536,6144),(6144,1),pointer=1)
        check(policy(NS(is_recompute=False,op_output=None),mm,a,w)=='SAVE','original selected MLP MM still cached')
        check(metadata['counts']['saved_calls']==1 and metadata['attention_av_cache']['counts']['saved_calls']==1,'MLP and AV counters independent')
        rejects(lambda:policy(NS(is_recompute=True,op_output=output),bmm,p,v),'policy replay-phase misuse rejected')
        rejects(lambda:policy(NS(is_recompute=False,op_output=Tensor((8,7437,256),(7437*256,256,1),'F32')),bmm,p,v),
            'represented output dtype mismatch rejected')
        metadata['attention_av_cache']['records'][:]=[{}]*245
        rejects(lambda:policy(NS(is_recompute=False,op_output=output),bmm,p,v),'245-record bound rejected before additional output record')
        rejects(lambda:candidate.configure(text,'mlp_capacity',source_path,hashlib.sha256(source.encode()).hexdigest()),'unapproved factory mode rejected')
        fake.cuda.get_device_properties=lambda _:NS(total_memory=24*2**30)
        rejects(lambda:candidate.configure(text,'mlp_window_capacity',source_path,hashlib.sha256(source.encode()).hexdigest()),'24GiB route cannot enable AV extension')
    finally:
        for key,value in saved.items():
            if value is None:sys.modules.pop(key,None)
            else:sys.modules[key]=value
    prep=dict(default_off=True,dispatch_admitted=False,hold_reason='HELD',source_sha256={'x':'y'},protected={'value':1})
    plan=copy.deepcopy(prep);plan.update(default_off=False,dispatch_admitted=True,hold_reason=None,
        root_source_admission=dict(path='review',sha256='hash'));plan['source_sha256']['review']='hash'
    entry.plan_contract(prep,plan);checks.append('exact prospective root plan additions accepted')
    bad=copy.deepcopy(plan);bad['unknown']=1;rejects(lambda:entry.plan_contract(prep,bad),'unknown root field rejected')
    bad=copy.deepcopy(plan);bad['protected']['value']=2;rejects(lambda:entry.plan_contract(prep,bad),'protected policy replacement rejected')
    command=[sys.executable,str(Path(entry.__file__))]
    result=subprocess.run(command,capture_output=True,text=True,timeout=10,check=True)
    check(json.loads(result.stdout)==dict(status='DEFAULT_OFF',framework_imports=0,GPU_calls=0),'real default-off CLI exits with no framework/model/plan reads')
    check('torch' not in sys.modules and 'numpy' not in sys.modules,'proof imports no framework')
    return checks


if __name__=='__main__':
    os.sched_setaffinity(0,{47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));started=time.monotonic()
    checks=prove();value=dict(schema='e2b_attention_AV_cache_source_interface_proof_v1',status='PASS',checks=checks,
        check_count=len(checks),wall_seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        CPU_affinity=[47],GPU_calls=0,framework_imports=0,scope='Stdlib source and fake-interface proof only; actual PyTorch checkpoint/LoRA gradients and resource behavior require the prospective exact-state pilot.',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(candidate.__file__),Path(entry.__file__),HERE.parent/'selective_checkpointing.py',ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/utils/checkpoint.py')})
    output=HERE/'e2b-sft-critical-path-av-cache-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=value['status'],checks=len(checks),seconds=value['wall_seconds'],RSS=value['peak_RSS_bytes'])))
