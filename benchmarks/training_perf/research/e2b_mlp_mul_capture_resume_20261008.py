"""Default-off passive native MLP multiply operands/partial-gradient capture.

The frozen compact/pointer control and native norms execute unchanged. Only
rank2/update1/first MLP has observers; every observer returns None.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import types

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from e2b_compact_sft_resume_20261008 import load, sha


def require(value,reason):
    if not value:
        raise ValueError(reason)


class Capture:
    def __init__(self,torch,module,spec,device):
        self.torch,self.module,self.spec,self.device=torch,module,spec,device
        self.tensors,self.metadata,self.initial={}, {}, {}
        self.calls={'activation':0,'up':0,'down':0}
        self.gradients={'gZ':0,'gA':0,'gU':0}
        self.handles=[module.act_fn.register_forward_hook(self.activation),
            module.up_proj.register_forward_hook(self.up),module.down_proj.register_forward_pre_hook(self.down)]

    def retain(self,name,value):
        require(value.dtype==self.torch.bfloat16 and value.device==self.device
                and list(value.shape)==self.spec['shape'], 'Captured original BF16 shape/device differs: '+name)
        self.metadata[name]={'shape':list(value.shape),'stride':list(value.stride()),
            'dtype':str(value.dtype),'device':str(value.device),'requires_grad':value.requires_grad}
        self.tensors[name]=value.detach().to(device='cpu',copy=True).contiguous()

    def hook(self,name):
        def observed(gradient):
            self.gradients[name]+=1
            require(self.gradients[name]==1,'Ambiguous/repeated original partial gradient: '+name)
            self.retain(name,gradient)
            # None preserves exactly the incoming gradient object and values.
        return observed

    def activation(self,module,args,output):
        self.calls['activation']+=1
        if 'A' in self.tensors:
            return
        require(len(args)==1 and output.requires_grad,'Original activation must have one differentiable tensor output')
        self.retain('G',args[0]);self.retain('A',output)
        self.initial['A']=output
        self.handles.append(output.register_hook(self.hook('gA')))

    def up(self,module,args,output):
        self.calls['up']+=1
        if 'U' in self.tensors:
            return
        require('A' in self.initial and output.requires_grad,'Original gate/activation/up evaluation order differs')
        self.retain('U',output);self.initial['U']=output
        self.handles.append(output.register_hook(self.hook('gU')))

    def down(self,module,args):
        self.calls['down']+=1
        if 'Z' in self.tensors:
            return
        require(len(args)==1 and set(self.initial)=={'A','U'},'Original product producer coverage differs')
        value=args[0];node=value.grad_fn
        require(value.requires_grad and node is not None and type(node).__name__=='MulBackward0',
                'down_proj input must be the original differentiable elementwise product')
        edges=node.next_functions
        require(len(edges)==2 and edges[0][0] is self.initial['A'].grad_fn
                and edges[1][0] is self.initial['U'].grad_fn, 'Native product edges differ from captured A/U producers')
        self.product={'grad_fn':type(node).__name__,
            'next_functions':[type(edge[0]).__name__ for edge in edges],
            'source_single_consumer_required':True,'implicit_multiply_scale':1.,
            'partial_gradient_scope':'gA/gU are original native MulBackward0 outputs before GELU/up GEMM; gZ is original frozen down GEMM input gradient.'}
        self.retain('Z',value);self.handles.append(value.register_hook(self.hook('gZ')))
        self.initial.clear()

    def finish(self):
        require(set(self.tensors)=={'G','A','U','Z','gZ','gA','gU'} and all(v==1 for v in self.gradients.values()),
                'Incomplete or ambiguous native operand/partial-gradient capture')
        require(all(bool(self.torch.isfinite(value).all()) for value in self.tensors.values()), 'Nonfinite native MLP fixture')
        return {'module':self.spec['module'],'shape':self.spec['shape'],'tensors':self.metadata,
            'module_forward_observations':self.calls,'gradient_observations':self.gradients,'product':self.product,
            'forward_method_changed':False,'forward_replacements':0,'gradient_replacements':0,
            'replay_note':'Initial producer/output gradients only; replay module observations counted but outputs ignored.'}

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear();self.initial.clear()


def fork_source(source,patch):
    require(source.count(patch['old'])==1,'Passive observer source seam must occur exactly once')
    return source.replace(patch['old'],patch['new'],1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run',action='store_true');args=parser.parse_args()
    plan=json.loads(args.plan.read_text())
    if not args.run:
        print(json.dumps({'status':'prepared_only','Torch_imports':0,'GPU_calls':0,'automatic_promotion':False}));return
    require(plan['schema']=='e2b_native_mlp_mul_capture_preparation_v1' and plan['dispatch_admitted'] is True,
            'Native MLP capture requires root admission')
    for name,digest in plan['source_sha256'].items():
        require(sha(name)==digest,'Pinned original capture source changed: '+name)
    require(os.environ.get('WORLD_SIZE')=='6' and os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')==plan['uuids'],
            'Six ordered training UUIDs must be leased')
    import torch
    from safetensors.torch import save_file
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP,Gemma4RMSNorm
    rank=int(os.environ['LOCAL_RANK']);capture=None;completed=False
    original_mlp,original_norm=Gemma4TextMLP.forward,Gemma4RMSNorm.forward
    spec=plan['case']
    require(spec['module']=='module.text_model.layers.0.mlp' and spec['shape']==[1,7892,6144]
            and spec['hidden_size']==1536 and spec['activation']=='gelu_pytorch_tanh', 'First native MLP scope differs')
    def begin(policy,repetition,worker_args):
        nonlocal capture
        if rank!=2 or repetition!=1:
            return
        require(capture is None,'Native capture installed more than once')
        modules=dict(policy.named_modules());module=modules[spec['module']]
        require(type(module) is Gemma4TextMLP and module.intermediate_size==6144 and module.hidden_size==1536
                and module.config.hidden_activation==spec['activation']
                and all(not parameter.requires_grad for parameter in module.parameters()),
                'Captured MLP is not the frozen original first narrow block')
        capture=Capture(torch,module,spec,torch.device('cuda:2'))
    source=Path(plan['sft_worker']).read_text();fork=fork_source(source,plan['observer_patch'])
    require(hashlib.sha256(fork.encode()).hexdigest()==plan['executed_source_fork_sha256'],'Only reviewed observer fork admitted')
    composition=load(plan['composition_entry'],'_e2b_mlp_mul_capture_composition')
    original_load=composition.load;patched=[]
    def dispatch(path,name):
        module=original_load(path,name)
        if str(path)==plan['pointer_wrapper']:
            prior=module.load;patched.append((module,prior))
            def pointer_load(sourcepath,namespace):
                if str(sourcepath)!=plan['sft_worker']:
                    return prior(sourcepath,namespace)
                worker=types.ModuleType(namespace);worker.__file__=plan['sft_worker']
                worker.__dict__['_e2b_mlp_mul_capture_begin']=begin;sys.modules[namespace]=worker
                exec(compile(fork,plan['sft_worker'],'exec'),worker.__dict__)
                return worker
            module.load=pointer_load
        return module
    composition.load=dispatch
    sys.argv=[plan['composition_entry'],'--plan',str(args.plan),'--output',str(args.output),'--arm','compact','--run']
    record={}
    try:
        composition.main()
        if rank==2:
            require(capture is not None,'Original selected first MLP did not execute')
            record=capture.finish()
            save_file(capture.tensors,str(args.output/'rank2.mlp-mul.safetensors'))
        require(Gemma4TextMLP.forward is original_mlp and Gemma4RMSNorm.forward is original_norm,
                'Capture changed original MLP/norm methods')
        completed=True
    finally:
        if capture is not None:capture.close()
        composition.load=original_load
        for module,prior in patched:module.load=prior
        args.output.mkdir(parents=True,exist_ok=True)
        witness={'schema':'e2b_native_mlp_mul_capture_runtime_v1','rank':rank,'completed':completed,
            'plan_sha256':sha(args.plan),'entry_source_sha256':sha(__file__),
            'executed_source_fork_sha256':plan['executed_source_fork_sha256'],
            'original_MLP_forward_unchanged':Gemma4TextMLP.forward is original_mlp,
            'original_norm_forward_unchanged':Gemma4RMSNorm.forward is original_norm,
            'observer_replacements':0,'gradient_replacements':0,'hooks_removed':capture is None or not capture.handles,
            'composition_loader_restored':composition.load is original_load,'pointer_loader_bindings':len(patched),
            'canonical_sft_file_preserved':True,'capture':record,'automatic_promotion':False,'diagnostic_only':True}
        if rank==2 and completed:
            file=args.output/'rank2.mlp-mul.safetensors';witness['fixture']={'path':str(file),'sha256':sha(file)}
        with (args.output/f'mlp-mul-capture-runtime-rank{rank}.json').open('x') as stream:
            json.dump(witness,stream,indent=2,allow_nan=False);stream.write('\n')


if __name__=='__main__':
    main()
