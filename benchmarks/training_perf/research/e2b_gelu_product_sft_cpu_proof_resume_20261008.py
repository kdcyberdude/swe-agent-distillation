"""Stdlib fake-model wrapper routing/restoration proof, not GPU arithmetic."""
import ast
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace,ModuleType

HERE=Path(__file__).resolve().parent
ENTRY=HERE/'e2b_gelu_product_sft_resume_20261008.py'
ENTRY_SHA='1f2f1cb32e5c74cd19e0180ae490de4fe7572f0b3176389b5b84e0e153cb3488'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    began=time.monotonic();assert sorted(os.sched_getaffinity(0))==[38,39];assert sha(ENTRY)==ENTRY_SHA
    checks=[]
    def check(n,x):assert x,n;checks.append(n)
    def reject(n,callback):
        try:callback()
        except ValueError:checks.append(n);return
        raise AssertionError(n+' accepted')
    spec=importlib.util.spec_from_file_location('_gelu_wrapper_proof',ENTRY);entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
    check('original_import_no_real_framework',all(n not in sys.modules for n in ('torch','triton','numpy')))
    off=subprocess.run([sys.executable,str(ENTRY),'--plan','/no-plan','--output','/no-output','--gelu-arm','fused'],capture_output=True,text=True,check=True)
    check('actual_default_off_no_file_GPU_or_promotion',json.loads(off.stdout)=={'status':'prepared_only','GPU_calls':0,'automatic_promotion':False})
    events=[];grad_enabled=True
    class Value:
        def __init__(self,shape=(1,3,1536),cuda=True,dtype='BF16'):
            self.shape=shape;self.ndim=len(shape);self.is_cuda=cuda;self.dtype=dtype
    class MLP:
        def __init__(self,width=6144):
            self.hidden_size=1536;self.intermediate_size=width;self.config=SimpleNamespace(hidden_activation='gelu_pytorch_tanh')
            self.weights=[SimpleNamespace(requires_grad=False,is_cuda=True,dtype='BF16') for _ in range(3)]
        def parameters(self):return iter(self.weights)
        def gate_proj(self,x):
            result=Value((1,x.shape[1],self.intermediate_size));events.append(('gate',x,result));return result
        def up_proj(self,x):
            result=Value((1,x.shape[1],self.intermediate_size));events.append(('up',x,result));return result
        def down_proj(self,x):events.append(('down',x));return ('down_output',x)
        def forward(self,x):events.append(('original',x));return ('original_output',x)
    def product(g,u):events.append(('product',g,u));return ('product_output',g,u)
    fake_torch=ModuleType('torch');fake_torch.bfloat16='BF16';fake_torch.is_grad_enabled=lambda:grad_enabled
    kernel=SimpleNamespace(product=product);original=MLP.forward
    for width in (6144,12288):
        events.clear();calls=Counter();module=MLP(width);value=Value();returned=entry.install(MLP,fake_torch,kernel,calls)
        try:
            result=module.forward(value)
            check(str(width)+'_original_method_returned',returned is original)
            check(str(width)+'_gate_up_product_down_exactly_once_order',list(e[0] for e in events)==['gate','up','product','down'])
            check(str(width)+'_same_input_both_projections',events[0][1] is events[1][1] is value)
            check(str(width)+'_product_consumes_actual_gate_up',events[2][1] is events[0][2] and events[2][2] is events[1][2])
            check(str(width)+'_same_product_delegated_to_down',events[3][1] is result[1] and result[1][0]=='product_output')
            check(str(width)+'_runtime_count',dict(calls)=={'forward_'+str(width):1})
        finally:MLP.forward=original
    fallbacks=[('CPU_input',lambda m,v:setattr(v,'is_cuda',False)),('F32_input',lambda m,v:setattr(v,'dtype','F32')),
        ('rank2',lambda m,v:(setattr(v,'shape',(3,1536)),setattr(v,'ndim',2))),
        ('batch2',lambda m,v:setattr(v,'shape',(2,3,1536))),('zero_tokens',lambda m,v:setattr(v,'shape',(1,0,1536))),
        ('too_many_tokens',lambda m,v:setattr(v,'shape',(1,8193,1536))),('wrong_input_hidden',lambda m,v:setattr(v,'shape',(1,3,1535))),
        ('wrong_module_hidden',lambda m,v:setattr(m,'hidden_size',1535)),('other_intermediate',lambda m,v:setattr(m,'intermediate_size',4096)),
        ('other_activation',lambda m,v:setattr(m.config,'hidden_activation','relu')),
        ('trainable_weight',lambda m,v:setattr(m.weights[0],'requires_grad',True)),('CPU_weight',lambda m,v:setattr(m.weights[0],'is_cuda',False)),
        ('F32_weight',lambda m,v:setattr(m.weights[0],'dtype','F32'))]
    for label,change in fallbacks:
        events.clear();calls=Counter();module=MLP();value=Value();change(module,value);entry.install(MLP,fake_torch,kernel,calls)
        try:check(label+'_original_once_no_projection_or_product',module.forward(value)==('original_output',value) and events==[('original',value)] and dict(calls)=={'native_unsupported':1})
        finally:MLP.forward=original
    grad_enabled=False;events.clear();calls=Counter();module=MLP();value=Value();entry.install(MLP,fake_torch,kernel,calls)
    try:check('noGrad_native_quality_fallthrough',module.forward(value)==('original_output',value) and events==[('original',value)] and dict(calls)=={'native_unsupported':1})
    finally:MLP.forward=original;grad_enabled=True
    for tokens in (1,8192):
        events.clear();calls=Counter();entry.install(MLP,fake_torch,kernel,calls)
        try:MLP().forward(Value((1,tokens,1536)));check(str(tokens)+'_supported_token_boundary',dict(calls)=={'forward_6144':1})
        finally:MLP.forward=original
    with tempfile.TemporaryDirectory(prefix='e2b-gelu-SFT-interface-') as name:
        directory=Path(name);source=directory/'frozen.txt';source.write_text('SYNTHETIC SOURCE PIN')
        plan={'dispatch_admitted':True,'norm_arm':'fused','gelu_arm':'fused','source_sha256':{str(source):sha(source)},
            'gelu_kernel':str(directory/'kernel.py'),'norm_entry':str(directory/'norm.py')}
        Path(plan['gelu_kernel']).write_text('SYNTHETIC fake kernel');Path(plan['norm_entry']).write_text('SYNTHETIC fake selected delegate')
        path=directory/'plan.json';saved_argv=sys.argv[:];saved_load=entry.load;saved_modules={};saved_rank=os.environ.get('LOCAL_RANK');os.environ['LOCAL_RANK']='2'
        fake_gemma=ModuleType('transformers.models.gemma4.modeling_gemma4');fake_gemma.Gemma4TextMLP=MLP
        for n,m in [('torch',fake_torch),('transformers.models.gemma4.modeling_gemma4',fake_gemma)]:saved_modules[n]=sys.modules.get(n);sys.modules[n]=m
        try:
            for arm,fail in [('native',False),('fused',False),('fused',True)]:
                output=directory/(arm+('_failure' if fail else '_success'));plan['gelu_arm']=arm;path.write_text(json.dumps(plan));loads=[];delegations=[];events.clear()
                def selected_main():
                    delegations.append(sys.argv[:]);MLP().forward(Value())
                    if fail:raise ValueError('synthetic delegate failure')
                def load(p,n):
                    loads.append((p,n));return kernel if p==plan['gelu_kernel'] else SimpleNamespace(main=selected_main)
                entry.load=load;sys.argv=[str(ENTRY),'--plan',str(path),'--output',str(output),'--gelu-arm',arm,'--run']
                if fail:reject('delegate_failure_propagates',entry.main)
                else:entry.main()
                label=arm+('_failure' if fail else '_success');w=json.loads((output/'gelu-product-runtime-rank2.json').read_text())
                check(label+'_method_restored',MLP.forward is original and w['original_MLP_method_restored'] is True)
                check(label+'_single_selected_norm_delegation',delegations==[[plan['norm_entry'],'--run','--plan',str(path),'--norm-arm','fused','--output',str(output)]])
                check(label+'_source_stable_loader_names',loads==[(plan['gelu_kernel'],'_e2b_gelu_product_SFT_kernel'),(plan['norm_entry'],'_e2b_gelu_product_selected_norm')])
                check(label+'_witness_status_scope',w['completed'] is not fail and w['candidate_active'] is (arm=='fused') and w['original_SFT_source_forks']==0 and w['backward_arithmetic_native'] and w['automatic_promotion'] is False)
                check(label+'_native_arm_no_install_or_fused_routes_once',dict(w['calls'])==({} if arm=='native' else {'forward_6144':1}) and [e[0] for e in events]==(['original'] if arm=='native' else ['gate','up','product','down']))
            for label,changes in [('unadmitted',{'dispatch_admitted':False}),('wrong_norm',{'norm_arm':'native'}),('wrong_arm',{'gelu_arm':'native'}),('changed_source',{'source_sha256':{str(source):'b'*64}})]:
                altered={**plan,**changes};path.write_text(json.dumps(altered));loads.clear();sys.argv=[str(ENTRY),'--plan',str(path),'--output',str(directory/label),'--gelu-arm','fused','--run'];reject(label+'_before_loader_or_install',entry.main);check(label+'_no_load_or_method_change',loads==[] and MLP.forward is original)
        finally:
            entry.load=saved_load;sys.argv=saved_argv;MLP.forward=original
            for n,v in saved_modules.items():
                if v is None:sys.modules.pop(n,None)
                else:sys.modules[n]=v
            if saved_rank is None:os.environ.pop('LOCAL_RANK',None)
            else:os.environ['LOCAL_RANK']=saved_rank
    candidate=HERE/'e2b_gelu_product_autograd_resume_20261008.py';tree=ast.parse(candidate.read_text());backward=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='backward')
    expected=ast.parse('def backward(ctx,incoming):\n gate,up,activation=ctx.saved_tensors\n activation_gradient=incoming*up\n up_gradient=incoming*activation\n gate_gradient=torch.ops.aten.gelu_backward(activation_gradient,gate,approximate="tanh")\n return gate_gradient,up_gradient\n').body[0]
    check('exact_native_firstorder_BF16_mul_mul_Aten_tanh_backward_AST',ast.dump(ast.Module(body=backward.body,type_ignores=[]),include_attributes=False)==ast.dump(ast.Module(body=expected.body,type_ignores=[]),include_attributes=False))
    check('root_entry_immutable_and_no_real_framework_payload',sha(ENTRY)==ENTRY_SHA and all(n not in sys.modules for n in ('torch','triton','numpy')))
    elapsed=time.monotonic()-began;rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;check('bounded2CPU_2GiB_120s',elapsed<=120 and rss<=2*2**30)
    report={'schema':'e2b_gelu_product_SFT_interface_CPU_proof_v1','status':'PASS','entry_sha256':ENTRY_SHA,'proof_source_sha256':sha(__file__),
        'candidate_sha256':sha(candidate),'check_count':len(checks),'checks':checks,'wall_seconds':elapsed,'peak_RSS_bytes':rss,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'actual_future_SFT_output_reads':0,'actual_fixture_payload_reads':0,'GPU_calls':0,'real_framework_imports':0,
        'scope':'Stdlib fake tensor/model only: guards/projection routing/token boundaries/nativequalityfallthrough/defaultoff/exactstable selected delegation/sourceadmission/failurepropagation/methodrestoration. Native backward AST unchanged. No numericalCPU/GPU/Torch autograd, checkpoint/SAC or fulltraining qualification duplicated.'}
    out=HERE/'e2b-gelu-product-sft-resume-20261008-CPU-proof-v1.json'
    with out.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'checks':len(checks),'wall_seconds':elapsed,'peak_RSS_bytes':rss,'sha256':sha(out)}))


if __name__=='__main__':main()
