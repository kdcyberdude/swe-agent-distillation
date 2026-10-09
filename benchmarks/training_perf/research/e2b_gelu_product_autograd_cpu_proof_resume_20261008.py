"""Small source/interface proof; fake tensors, no framework or actual fixtures."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'e2b_gelu_product_autograd_resume_20261008.py'
OPERATION=HERE/'e2b_gelu_product_autograd_operation_resume_20261008.py'
KERNEL=HERE/'e2b_gelu_product_resume_20261008.py'


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47})
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,OPERATION,KERNEL)}
    raw=SOURCE.read_text();tree=ast.parse(raw);op=ast.parse(OPERATION.read_text());checks=[];calls=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    check('original_forward_kernel_exact_pin',pins[str(KERNEL)]=='8cf2edff3f9f5a0d60e5b9339a56d31520d053f6c4d8fd3cdad4dce14759b66c')
    check('single_original_forward_import',sum(isinstance(n,ast.ImportFrom) and n.module=='e2b_gelu_product_resume_20261008'
        and [a.name for a in n.names]==['_forward'] for n in tree.body)==1)
    backward=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='backward')
    check('first_order_explicitly_enforced', [ast.unparse(n) for n in backward.decorator_list]
        ==['staticmethod','torch.autograd.function.once_differentiable'])
    check('exact_original_native_local_VJP_source', [ast.unparse(n) for n in backward.body]==[
        'gate, up, activation = ctx.saved_tensors','activation_gradient = incoming * up',
        'up_gradient = incoming * activation',
        "gate_gradient = torch.ops.aten.gelu_backward(activation_gradient, gate, approximate='tanh')",
        'return (gate_gradient, up_gradient)'])
    class Tensor:
        def __init__(self,label,shape=(1,1024,6144),dtype='BF16',device='cuda:0',cuda=True,contiguous=False):
            self.label=label;self.shape=shape;self.dtype=dtype;self.device=device;self.is_cuda=cuda
            self.ndim=len(shape);self.packed=contiguous
        def contiguous(self):
            calls.append(('pack',self.label))
            return Tensor('packed:'+self.label,self.shape,self.dtype,self.device,self.is_cuda,True)
        def numel(self):
            n=1
            for x in self.shape:n*=x
            return n
        def __mul__(self,other):
            calls.append(('multiply',self.label,other.label))
            return Tensor('BF16('+self.label+'*'+other.label+')',self.shape,self.dtype,self.device,self.is_cuda,True)
    class Function:
        @classmethod
        def apply(cls,*inputs):
            calls.append(('apply',cls.__name__,tuple(t.label for t in inputs)))
            return Tensor('apply-result',inputs[0].shape)
    def once_differentiable(fn):
        fn._declared_first_order=True;return fn
    def gelu(t,approximate):
        calls.append(('native_gelu',t.label,approximate));return Tensor('gelu('+t.label+')',t.shape)
    def gelu_backward(incoming,gate,approximate):
        calls.append(('native_gelu_backward',incoming.label,gate.label,approximate))
        return Tensor('native-gG',gate.shape)
    fresh=[]
    def empty_like(t):
        result=Tensor('fresh'+str(len(fresh)),t.shape,t.dtype,t.device,t.is_cuda,True);fresh.append(result);return result
    class Launch:
        def __getitem__(self,grid):
            def kernel(*args,**kwargs):calls.append(('kernel',grid,args,kwargs))
            return kernel
    torch=ModuleType('torch');torch.bfloat16='BF16';torch.empty_like=empty_like
    torch.autograd=SimpleNamespace(Function=Function,function=SimpleNamespace(once_differentiable=once_differentiable))
    torch.ops=SimpleNamespace(aten=SimpleNamespace(gelu_backward=gelu_backward))
    torch.nn=SimpleNamespace(functional=SimpleNamespace(gelu=gelu))
    triton=ModuleType('triton');triton.cdiv=lambda x,y:(x+y-1)//y
    kernel=ModuleType('e2b_gelu_product_resume_20261008');kernel._forward=Launch()
    names={'torch':torch,'triton':triton,'e2b_gelu_product_resume_20261008':kernel}
    check('no_real_framework_preimport',not any(n in sys.modules for n in names))
    try:
        sys.modules.update(names);ns={'__name__':'source_interface_only','__file__':str(SOURCE)}
        exec(compile(raw,str(SOURCE),'exec'),ns)
        for tokens in (1,1024,7892,8192):
            for width in (6144,12288):
                a=Tensor('G',(1,tokens,width));b=Tensor('U',a.shape)
                check('supported_'+str(tokens)+'_'+str(width),ns['supported'](a,b) is True)
        bad=[('zero_tokens',Tensor('G',(1,0,6144)),Tensor('U',(1,0,6144))),
            ('too_many_tokens',Tensor('G',(1,8193,6144)),Tensor('U',(1,8193,6144))),
            ('other_width',Tensor('G',(1,8,6145)),Tensor('U',(1,8,6145))),
            ('batch2',Tensor('G',(2,8,6144)),Tensor('U',(2,8,6144))),
            ('rank2',Tensor('G',(8,6144)),Tensor('U',(8,6144))),
            ('dtype',Tensor('G',dtype='F32'),Tensor('U',dtype='F32')),
            ('CPU',Tensor('G',device='cpu',cuda=False),Tensor('U',device='cpu',cuda=False)),
            ('other_device',Tensor('G'),Tensor('U',device='cuda:1')),
            ('different_shape',Tensor('G'),Tensor('U',(1,8,6144)))]
        for name,a,b in bad:check(name+'_unsupported',ns['supported'](a,b) is False)
        g,u=Tensor('G'),Tensor('U');calls.clear();a,z=ns['forward'](g,u)
        check('both_inputs_packed_exactly_once',calls[:2]==[('pack','G'),('pack','U')])
        launch=calls[-1];args=launch[2]
        check('packed_pointer_launch_and_original_dtype_shape',launch[0]=='kernel'
            and args[0].label=='packed:G' and args[1].label=='packed:U' and args[0].packed and args[1].packed
            and args[2] is a and args[3] is z and args[4:]==(g.numel(),1024)
            and launch[1]==((g.numel()+1023)//1024,)
            and launch[3]==dict(num_warps=4,enable_fp_fusion=True))
        check('fresh_distinct_two_outputs',a is not z and a not in (g,u) and z not in (g,u)
            and a.shape==z.shape==g.shape and a.dtype==z.dtype=='BF16')
        ctx=SimpleNamespace();ctx.save_for_backward=lambda *values:setattr(ctx,'saved_tensors',values)
        calls.clear();out=ns['GELUProduct'].forward(ctx,g,u)
        check('ctx_saves_original_inputs_and_represented_activation',ctx.saved_tensors[0] is g
            and ctx.saved_tensors[1] is u and ctx.saved_tensors[2] is not out
            and ctx.saved_tensors[2].dtype=='BF16')
        activation=ctx.saved_tensors[2];incoming=Tensor('gZ');calls.clear()
        gg,gu=ns['GELUProduct'].backward(ctx,incoming)
        check('backward_original_BF16_product_order_and_native_tanh',calls==[
            ('multiply','gZ','U'),('multiply','gZ',activation.label),
            ('native_gelu_backward','BF16(gZ*U)','G','tanh')]
            and gg.label=='native-gG' and gu.label=='BF16(gZ*'+activation.label+')')
        check('first_order_marker_present',ns['GELUProduct'].backward._declared_first_order is True)
        calls.clear();ns['product'](g,u)
        check('supported_product_only_custom_apply',calls==[('apply','GELUProduct',('G','U'))])
        calls.clear();cg,cu=Tensor('G',device='cpu',cuda=False),Tensor('U',device='cpu',cuda=False)
        ns['product'](cg,cu)
        check('unsupported_product_original_native_fallback',calls==[('native_gelu','G','tanh'),('multiply','gelu(G)','U')])
        try:ns['forward'](cg,cu)
        except ValueError:check('direct_unsupported_forward_rejected',True)
        else:raise AssertionError('unsupported forward')
    finally:
        for name in names:sys.modules.pop(name,None)
    cases=next(n.value for n in op.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='CASES')
    check('three_scope_honest_operation_cases',ast.literal_eval(cases)==[
        ('captured_narrow',7892,1),('retained_prefix_narrow',1024,1),('duplicated_prefix_wide',1024,2)])
    run=next(n for n in op.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    text=ast.unparse(run)
    check('CPU1_threads1_interop1_resource_contract',"len(os.sched_getaffinity(0)) == 1" in text
        and 'torch.set_num_threads(1)' in text and 'torch.set_num_interop_threads(1)' in text
        and "'CPU_threads': 1" in text and "'host_RAM_GiB': 8" in text and "'GPU_NVML_added_GiB': 4" in text
        and "'GPU_allocator_GiB': 3.5" in text and "'worker_seconds': 170" in text and "'external_seconds': 180" in text)
    check('sequential_GPU1_GPU4_exact_UUID_capability_leases',"inherited_leases((1, 4))" in text
        and 'enumerate((1, 4))' in text and 'torch.cuda.set_device(device)' in text
        and 'get_device_capability(device)' in text and 'get_device_properties(device).uuid' in text)
    check('actual_prefix_wide_geometry_declared',"t[:, :tokens].repeat(1, 1, repeat_width).contiguous().to(device)" in text
        and "'actual_wide_model_inputs_captured': False" in text)
    proof=next(n.value for n in ast.walk(run) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='proof')
    check('FULL_ten_BF16_output_arrays',set(ast.literal_eval(k) for k in proof.keys)=={
        'native.A','native.Z','candidate.Z','native.gG','native.gU','candidate.gG','candidate.gU',
        'represented.A','represented.Z','represented.gU'})
    check('original_grad_calls_firstorder_noaccumulation',text.count('retain_graph=False, create_graph=False')==2
        and "'input_grad_buffers_unchanged': gate.grad is None and up.grad is None" in text)
    check('fullfinite_and_rawBF16_native_candidate_captured_gates',"torch.isfinite(tensor).all()" in text
        and "proof['native.' + n].view(torch.int16)" in text and "proof['candidate.' + n].view(torch.int16)" in text
        and "proof['represented.' + n].view(torch.int16)" in text and 'all(matches.values()) and all(captured.values())' in text)
    check('all_export_arrays_contiguous_before_safetensors',"t.detach().cpu().contiguous()" in text
        and "save_file(exported, str(path))" in text)
    check('no_operation_timing_training_or_quality_promotion',all(s in text for s in (
        "'higher_order_autograd_qualified': False","'performance_qualified': False",
        "'training_quality_qualified': False","'automatic_promotion': False"))
        and not any(isinstance(n,ast.Call) and any(s in ast.unparse(n.func) for s in ('perf_counter','Event','Adam','AdamW')) for n in ast.walk(run)))
    completed=subprocess.run(['/usr/bin/python3',str(OPERATION)],capture_output=True,text=True,timeout=10,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'})
    check('actual_worker_default_off_no_Torch_GPU',completed.returncode==0 and json.loads(completed.stdout)==
        dict(dispatch_admitted=False,Torch_imported=False,GPU_calls=0))
    check('source_snapshots_stable',all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items()))
    check('stdlib_only_no_real_frameworks',not any(n in sys.modules for n in ('torch','triton','numpy','transformers','vllm')))
    record=dict(schema='e2b_gelu_product_autograd_source_interface_CPU_proof_v1',status='PASS',
        created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=pins,checks=len(checks),passed_checks=checks,
        CPU_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        actual_fixture_reads=0,GPU_calls=0,framework_imports=0,service_launches=0,
        coverage_limit='Source AST and synthetic metadata/symbolic tensor interface only. Does not execute Torch autograd, CUDA/Triton, first-order numerical values, higher-order rejection machinery, future archive/runtime admission, or actual represented fixture bytes.')
    out=HERE/'e2b-gelu-product-autograd-resume-20261008-cpu-proof-v1.json'
    with out.open('x') as f:json.dump(record,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=record['status'],checks=record['checks'],wall_seconds=record['wall_seconds'],
        peak_RSS_bytes=record['peak_RSS_bytes'],proof=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest())))


if __name__=='__main__':main()
