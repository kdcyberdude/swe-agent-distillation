"""Held fresh current case1: pre-reduction and actual attention/RoPE operands."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import FunctionType

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
STEM='sft31-current-case1-local-capture-resume-20261009-'
PREP=HERE/(STEM+'preparation-v1.json');AP=HERE/(STEM+'admitted-plan-v1.json')
BASE=HERE/'sft31_ignored_frozen_two_layer_worker_resume_20261009_v2.py'


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def admission():
    prep,plan=read(PREP),read(AP)
    require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True
        and prep['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True,'Root local-capture admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256')),'Protected fresh case1/capture/math/resource contract')
    review=plan['root_source_admission'];require(plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),review['path']:review['sha256']},'Exact source overlay')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Frozen capture dependency changed: '+path)


ATTENTION_BEFORE='                        output = kernel._attend(q, k, v, start, k_start, ctx.window, ctx.scaling)'
ATTENTION_AFTER='''                        _capture_attention_leaf(q, k, v, start, k_start, ctx.window, ctx.scaling,
                            q_start, q_stop, grad_output[:, start:end, q_start:q_stop].transpose(1, 2))
                        output = kernel._attend(q, k, v, start, k_start, ctx.window, ctx.scaling)'''


def attention_source(source):
    require(source.count(ATTENTION_BEFORE)==1 and ATTENTION_AFTER not in source,'Unique original efficient backward capture seam')
    changed=source.replace(ATTENTION_BEFORE,ATTENTION_AFTER,1)
    require(changed.replace(ATTENTION_AFTER,ATTENTION_BEFORE,1)==source,'Attention full-source inverse; native operations/rounding/ordering preserved')
    ast.parse(changed);return changed


class Capture:
    def __init__(self,torch,phase,rank,mode):
        self.torch,self.phase,self.rank,self.mode=torch,phase,rank,mode
        self.arrays,self.records,self.handles,self.restores={},[],[],[]
        self.active=False;self.serial=0;self.pre_groups=[]

    def layout(self,t):
        return {'shape':list(t.shape),'stride':list(t.stride()),'dtype':str(t.dtype),
            'storage_offset':t.storage_offset(),'data_pointer_mod256':t.data_ptr()%256,'device':str(t.device)}

    def observe(self,name,t,keep=False):
        require(not any(r['name']==name for r in self.records),'Duplicate actual local boundary: '+name)
        cpu=t.detach().cpu().contiguous();raw=cpu.view(self.torch.uint8).numpy()
        require(self.torch.isfinite(cpu).all(),'Nonfinite actual local boundary')
        self.records.append({'name':name,'layout':self.layout(t),'raw_SHA256':hashlib.sha256(memoryview(raw)).hexdigest(),
            'event_index':self.serial,'monotonic_ns':time.monotonic_ns(),'payload_retained':keep})
        self.serial+=1
        if keep:
            require(name not in self.arrays,'Duplicate actual operand');self.arrays[name]=cpu
            require(sum(v.numel()*v.element_size() for v in self.arrays.values())<=128*2**20,'Per-rank capture128MiB cap')

    def gradient(self,name,selection=None):
        def hook(g):
            self.observe(name,g)
            if selection is not None and self.rank==4:self.observe(name+'.selected',selection(g),True)
            # Return None: original accumulated gradient remains unchanged.
        return hook

    def attention_leaf(self,q,k,v,start,kstart,window,scale,qstart,qstop,incoming):
        self.active=self.rank==4 and start==1024 and qstart==20 and qstop==24 and window is None
        if self.active:
            require(kstart==0 and q.shape==incoming.shape==(1,4,1024,512) and k.shape==v.shape==(1,1,2048,512)
                and q.dtype==self.torch.bfloat16 and k.dtype==v.dtype==self.torch.float32 and scale==1.,'Declared actual rank4/global tile/head group')
            for name,t in [('attention.leaf.Q',q),('attention.leaf.K',k),('attention.leaf.V',v),('attention.leaf.gO',incoming)]:self.observe(name,t,True)

    def install(self,policy):
        torch=self.torch
        from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
        layer=policy.text_model.layers[1];require(layer.self_attn.layer_type=='full_attention','Original layer5 full attention')
        def q_before(module,args):
            if self.phase[0]=='forward':self.observe('layer5.q_norm.X',args[0])
        def q_after(module,args,out):
            if self.phase[0]!='forward':return
            self.observe('layer5.q_norm.Y',out)
            out.register_hook(self.gradient('layer5.q_norm.gY',lambda g:g[:,1024:2048,20:24,:]))
        self.handles.extend([layer.self_attn.q_norm.register_forward_pre_hook(q_before),layer.self_attn.q_norm.register_forward_hook(q_after)])
        original=layer.self_attn.forward.__func__
        old_rotary=original.__globals__['apply_rotary_pos_emb']
        def rotary(inputs,cos,sin,*args,**kwargs):
            out=old_rotary(inputs,cos,sin,*args,**kwargs)
            if self.phase[0]=='forward':
                label='query' if inputs.shape[2]==32 else 'key'
                require(inputs.shape[2] in (4,32),'Actual full attention Q/K rotary heads')
                self.observe('rotary.'+label+'.X',inputs);self.observe('rotary.'+label+'.Y',out)
                if self.rank==4 and label=='query':
                    for name,t in [('rotary.query.X.selected',inputs[:,1024:2048,20:24,:]),
                        ('rotary.query.Y.selected',out[:,1024:2048,20:24,:]),
                        ('rotary.cos.selected',cos[:,1024:2048,:]),('rotary.sin.selected',sin[:,1024:2048,:])]:self.observe(name,t,True)
                if out.requires_grad:out.register_hook(self.gradient('rotary.'+label+'.gY',
                    (lambda g:g[:,1024:2048,20:24,:]) if label=='query' else None))
            return out
        replacement=FunctionType(original.__code__,{**original.__globals__,'apply_rotary_pos_emb':rotary},
            original.__name__,original.__defaults__,original.__closure__);replacement.__kwdefaults__=original.__kwdefaults__
        from types import MethodType
        original_bound=layer.self_attn.forward;layer.self_attn.forward=MethodType(replacement,layer.self_attn)
        self.restores.append(lambda:setattr(layer.self_attn,'forward',original_bound))
        import gemma_tiled_efficient_training_v8 as attention
        source=Path(attention.__file__).read_text();tree=ast.parse(attention_source(source))
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_ReleasedInputsBackward')
        ns={**vars(attention),'_capture_attention_leaf':self.attention_leaf}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),__file__+':native_attention_capture_inverse','exec'),ns)
        old_backward=attention._ReleasedInputsBackward.backward
        attention._ReleasedInputsBackward.backward=staticmethod(ns['_ReleasedInputsBackward'].backward)
        self.restores.append(lambda:setattr(attention._ReleasedInputsBackward,'backward',staticmethod(old_backward)))
        old_sdpa=torch.nn.functional.scaled_dot_product_attention
        def sdpa(q,k,v,*args,**kwargs):
            out=old_sdpa(q,k,v,*args,**kwargs)
            if self.active:
                require(q.dtype==k.dtype==v.dtype==torch.float32 and q.shape==(1,4,1024,512),'Actual selected efficient operands')
                for name,t in [('attention.efficient.Q',q),('attention.efficient.K',k),('attention.efficient.V',v)]:self.observe(name,t,True)
                mask=kwargs.get('attn_mask');require(mask is not None and mask.dtype==torch.bool,'Original actual causal bool mask')
                self.observe('attention.efficient.mask',mask,True)
                q.register_hook(self.gradient('attention.efficient.gQ_FP32',lambda g:g))
                out.register_hook(self.gradient('attention.efficient.gO_FP32',lambda g:g))
            return out
        torch.nn.functional.scaled_dot_product_attention=sdpa
        self.restores.append(lambda:setattr(torch.nn.functional,'scaled_dot_product_attention',old_sdpa))
        old_post=FSDPParamGroup.post_backward
        def post(group,*args,**kwargs):
            names=[]
            for p in group.fsdp_params:
                live=getattr(p,'_unsharded_param',None)
                if live is not None and live.grad is not None:
                    require('lora_' in p._param_fqn,'Original local trainable boundary')
                    self.observe('pre_reduce.'+p._param_fqn,live.grad,True);names.append(p._param_fqn)
            self.pre_groups.append({'module':group._module_fqn,'parameter_names':names,'reduce_dtype':str(group._reduce_dtype)})
            return old_post(group,*args,**kwargs)
        FSDPParamGroup.post_backward=post;self.restores.append(lambda:setattr(FSDPParamGroup,'post_backward',old_post))

    def finish(self,output,policy):
        from safetensors.torch import save_file
        require(len([n for n in self.arrays if n.startswith('pre_reduce.')])==6,'All6 local pre-reduction LoRA matrices')
        if self.rank==4:
            require(all(n in self.arrays for n in ('attention.efficient.gQ_FP32.selected','attention.efficient.gO_FP32.selected',
                'rotary.cos.selected','rotary.sin.selected','rotary.query.gY.selected','layer5.q_norm.gY.selected')),'Missing actual selected attention/RoPE gradients')
        path=output/f'rank{self.rank}.local.safetensors';save_file(self.arrays,str(path))
        require(path.stat().st_size<=128*2**20,'Per-rank file128MiB cap')
        with (output/f'rank{self.rank}.local.json').open('x') as stream:
            json.dump({'status':'CURRENT_CASE1_LOCAL_PRE_REDUCTION_AND_ACTUAL_ATTENTION_ROPE_CAPTURED',
                'rank':self.rank,'mode':self.mode,'records':self.records,'pre_reduction_groups':self.pre_groups,
                'payload':{'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size},
                'original_gate_changed':False,'diagnostic_timing':True,'accuracy_assessed':False,
                'training_quality':'UNMEASURED','scope':'Current same original fixtures, fresh case1 only. Readonly hooks return None and original methods run once. Local hashes locate differing boundaries; ordering/timing and CPU copies are diagnostic. Actual selected operands only qualify later common-input references after strict independent binding.'},stream,indent=2,allow_nan=False);stream.write('\n')

    def close(self):
        for h in self.handles:h.remove()
        for restore in reversed(self.restores):restore()


def namespace():
    import sft31_ignored_frozen_two_layer_worker_resume_20261009_v2 as base
    # Current worker and all math remain frozen; only namespace observer/case routes change.
    source=base.instrument(base.ORIGINAL.read_text())
    pairs=[('for case, lengths in enumerate(LENGTHS):','for case, lengths in enumerate(LENGTHS, start=1):'),
        ('            for case in range(2):','            for case in (1,):'),
        ('    metadata, phase = {}, ["forward"]','    metadata, phase = {}, ["forward"]\n    capture = _Capture(torch, phase, rank, mode)\n    capture.install(policy)'),
        ('    finally:\n        hooks.__init__, FSDPState._pre_backward = old_init, old_pre',
         '        capture.finish(output, policy)\n    finally:\n        capture.close()\n        hooks.__init__, FSDPState._pre_backward = old_init, old_pre')]
    changed=source
    for before,after in pairs:
        require(changed.count(before)==1,'Exact current component observer seam');changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(pairs):restored=restored.replace(after,before,1)
    require(restored==source,'All current original fixtures/loader/owner/arithmetic/gates inverse')
    tree=ast.parse(changed);tree.body.pop()
    from sft31_row_first_loader_facade_resume_20261009_v1 import row_first_quantized
    ns={'__file__':str(Path(__file__).resolve()),'__name__':'held_fresh_current_case1_capture',
        '_current_native_source':base._current_native_source,'_row_first_quantized':row_first_quantized,
        '_loader_proof':base._loader_proof,'_startup_envelope':base._startup_envelope,'resource':resource,'_Capture':Capture}
    exec(compile(tree,__file__+':current_component_observer_inverse','exec'),ns)
    ns['PLAN']=AP;ns['LENGTHS']=(ns['LENGTHS'][1],)
    return ns


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path)
    p.add_argument('--_rank',choices=('control','candidate'));p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run and not a._rank:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0}');return
    require(a.output and (a._rank or a.plan==AP),'Exact capture plan/output');admission();ns=namespace()
    if a._rank:ns['rank_run'](a._rank,a.output)
    else:ns['controller'](a.output)


if __name__=='__main__':main()
