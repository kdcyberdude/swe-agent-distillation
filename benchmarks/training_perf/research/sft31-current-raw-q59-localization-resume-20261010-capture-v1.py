"""Default-off, no-arithmetic observation of original q59/q58 projection boundaries."""
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
import threading

TARGETS=('text_model.layers.59.self_attn.q_proj','text_model.layers.58.self_attn.q_proj')
EXPECTED_T=1225
PAYLOAD_CAP=512*2**20
BACKWARD_SHA={'control':'c0877e5fdd1af6256c243de9195ccf444a9e7c556fde5c0139eefb9687931348',
              'candidate':'9f264a99b026aa18aa8eca2943b0553906dd6353a7bf22a47b972c1b51d492ce'}
FORWARD_SHA={'control':'5601c88d6b41d17a0908380eafdc8322b37b204edbe764725f18c31535eeab4d',
             'candidate':'f2593a52c5b38d14e66b661ed5249f1df5a482bcab56e70f500a89814867c93c'}
LORA_SHA='2aa54b5d8dab6a7e6a7b07b6d27180abc5635ca51e1ba5b208df0ffa439510a7'


def require(ok,message):
    if not ok:raise ValueError(message)


def instrument_backward(source,raw):
    statement='weight = owner.decode_weight(q, scales)' if raw else '(weight,) = ctx.saved_tensors'
    lines=[line for line in source.splitlines(True) if line.strip()==statement]
    require(len(lines)==1 and '_observe_weight' not in source,'Exact original single weight-unpack/decode seam')
    before=lines[0];indent=before[:len(before)-len(before.lstrip())]
    after=before+indent+'_observe_weight(ctx, weight)\n'
    changed=source.replace(before,after,1)
    require(changed.replace(after,before,1)==source,'Whole original backward inverse')
    return changed


class Disabled:
    def set_step(self,*args):pass
    def finish_step(self):pass
    def finish(self,completed):return {'rank_selected':False,'observers_restored':True}


class Scope:
    def __init__(self,policy,output,rank,mode,torch):
        self.torch,self.output,self.rank,self.mode=torch,Path(output),rank,mode
        self.local=threading.local();self.records={};self.values={};self.bytes=0;self.closed=False
        self.context=None;self.handles=[];self.methods=[];self.patched=[];self.source_inverses=[]
        self.projections={}
        modules=dict(policy.named_modules());self.projections={name:modules[name] for name in TARGETS}
        self.calls={name:0 for name in TARGETS};classes={}
        for name,projection in self.projections.items():
            base=projection.base_layer;spec=base._actor_native_marlin_spec
            require(spec['layer'] in (58,59) and spec['stem'].endswith('.self_attn.q_proj')
                    and spec['shape']==(16384 if spec['layer']==59 else 8192,5376),'Exact last two original q projections')
            original=projection._original_forward
            require(hashlib.sha256(textwrap.dedent(inspect.getsource(original)).encode()).hexdigest()==LORA_SHA,'Exact original BF16 LoRA formula required')
            def routed(module,inputs,_name=name,_original=original):
                if self.context is None or self.calls[_name]>=2:return _original(module,inputs)
                part=self.calls[_name];self.calls[_name]+=1
                require(tuple(inputs.shape)==(1,1024 if part==0 else 201,5376),'Original1024+201 split; no invented rows')
                record_id=_name+':'+str(part)
                self.records[record_id]={'name':_name,'part':part,'row_range':[0,1024] if part==0 else [1024,1225],
                    'input_object_id':id(inputs),'spec':dict(module.base_layer._actor_native_marlin_spec),'tensors':{},'backward_completed':False}
                self.retain(record_id,'X',inputs)
                previous=getattr(self.local,'record',None);self.local.record=record_id
                try:return _original(module,inputs)
                finally:self.local.record=previous
            projection._original_forward=routed
            self.methods.append((projection,original,routed))
            self.handles.append(projection.lora_A.register_forward_hook(self.A_hook(name)))
            self.handles.append(projection.lora_B.register_forward_hook(self.B_hook(name)))
            function=base.forward.__func__
            if mode=='control':
                cls=function.__globals__['NativeMarlinFixedBase']
            else:
                nonlocals=inspect.getclosurevars(function).nonlocals
                cls=nonlocals['function']
                require(cls.__name__=='OwnerFixedBase','Actual private owner autograd class')
            classes[id(cls)]=cls
        require(len(classes)==1,'One actual original autograd implementation')
        for cls in classes.values():self.patch(cls)

    def retain(self,record_id,name,value):
        torch=self.torch
        with torch.no_grad():
            require(value.dtype==torch.bfloat16 and value.device.type=='cuda','Actual original BF16 CUDA boundary')
            key=record_id+'|'+name;require(key not in self.values,'One initial producer/incoming-gradient contribution')
            size=value.numel()*2;require(self.bytes+size<=PAYLOAD_CAP,'Before-copy512MiB observation cap')
            cpu=value.detach().to('cpu').contiguous();flat=cpu.reshape(-1)
            for start in range(0,flat.numel(),262144):require(bool(torch.isfinite(flat[start:start+262144]).all()),'Finite retained boundary')
            self.values[key]=cpu;self.bytes+=size
            self.records[record_id]['tensors'][name]={'shape':list(value.shape),'stride':list(value.stride()),
                'storage_offset':value.storage_offset(),'dtype':str(value.dtype),'device':str(value.device),
                'represented_sha256':hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()}

    def A_hook(self,name):
        def observe(module,args,output):
            record=getattr(self.local,'record',None)
            if record is None:return
            self.retain(record,'h',output)
            key=name+':0'
            if 'A' not in self.records[key]['tensors']:
                require(tuple(module.weight.shape)==(32,5376) and not hasattr(module.weight,'placements'),'Actual full unshardedA')
                self.retain(key,'A',module.weight)
        return observe

    def B_hook(self,name):
        def observe(module,args,output):
            record=getattr(self.local,'record',None)
            if record is None:return
            with self.torch.no_grad():
                value=module.weight.detach().to('cpu')
                require(not bool(value.ne(0).any()),'Original first-update B remains zero before Adam')
                self.records[record]['B_zero']=True
                self.records[record]['LoRA_scaling']=float(self.projections[name].scaling)
            def incoming(gradient):
                self.retain(record,'gO_B',gradient)
                return gradient
            self.handles.append(output.register_hook(incoming))
        return observe

    def observe_weight(self,ctx,weight):
        record=getattr(ctx,'_q59_observation_id',None)
        if record is None:return
        name=self.records[record]['name'];first=name+':0'
        require(tuple(weight.shape)==tuple(self.records[record]['spec']['shape']),'Actual original backward W geometry')
        if 'W' not in self.records[first]['tensors']:
            self.retain(first,'W',weight)
            digest=self.records[first]['tensors']['W']['represented_sha256']
        else:
            with self.torch.no_grad():
                cpu=weight.detach().to('cpu').contiguous()
                digest=hashlib.sha256(cpu.view(self.torch.uint8).numpy().tobytes()).hexdigest()
        require(self.records[first]['tensors']['W']['represented_sha256']==digest,'Same original W across both source chunks')
        self.records[record]['W_witness_record']=first

    def patch(self,cls):
        original_forward,original_backward=cls.forward,cls.backward
        require(hashlib.sha256(textwrap.dedent(inspect.getsource(original_forward)).encode()).hexdigest()==FORWARD_SHA[self.mode],'Exact original native/raw forward body')
        source=inspect.getsource(original_backward)
        require(hashlib.sha256(textwrap.dedent(source).encode()).hexdigest()==BACKWARD_SHA[self.mode],'Exact original native/raw BF16 VJP body')
        changed=instrument_backward(source,self.mode=='candidate')
        namespace={**original_backward.__globals__,**inspect.getclosurevars(original_backward).nonlocals,
                   '_observe_weight':self.observe_weight}
        exec(compile(textwrap.dedent(changed),'<private_q59_observation_only_backward>','exec'),namespace)
        backward=namespace['backward'].__func__
        self.source_inverses.append({'original_source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'observation_source_sha256':hashlib.sha256(changed.encode()).hexdigest(),'whole_backward_inverse':True,
            'extra_decode_or_saved_tensor_unpack':False,'original_matmul_and_validation_unchanged':True})
        def observed_forward(ctx,*args):
            result=original_forward(ctx,*args)
            record=getattr(self.local,'record',None)
            if record is not None:
                require(id(args[0])==self.records[record]['input_object_id'],'Same actual original base input')
                ctx._q59_observation_id=record
                self.retain(record,'Y_base',result)
            return result
        def observed_backward(ctx,grad_output):
            record=getattr(ctx,'_q59_observation_id',None)
            if record is not None:self.retain(record,'gO_base',grad_output)
            result=backward(ctx,grad_output)
            if record is not None:
                self.retain(record,'gI_base',result[0]);self.records[record]['backward_completed']=True
            return result
        cls.forward,cls.backward=staticmethod(observed_forward),staticmethod(observed_backward)
        self.patched.append((cls,original_forward,original_backward,observed_forward,observed_backward))

    def set_step(self,repetition,batch_index,batch_sha,initial_adapter_sha,global_targets):
        require(not self.closed and self.context is None and repetition==1 and batch_index==0 and global_targets==417,'Only admitted original update1 after reset')
        require(batch_sha=='7b41825e25280365bc0e011f4558ce0fd17dfd2bfcefb95f90c6132e45f928c3' and len(initial_adapter_sha)==64,'Original fixedbatch/commoninitial witness')
        self.context={'repetition':1,'batch_index':0,'batch_sha256':batch_sha,'initial_adapter_sha256':initial_adapter_sha,'global_target_tokens':417}

    def finish_step(self):pass

    def finish(self,completed):
        errors=[]
        for cls,forward,backward,new_forward,new_backward in reversed(self.patched):
            if cls.forward is not new_forward or cls.backward is not new_backward:errors.append('Autograd observation ownership changed')
            cls.forward,cls.backward=staticmethod(forward),staticmethod(backward)
        for projection,forward,routed in self.methods:
            if projection._original_forward is not routed:errors.append('LoRA observation ownership changed')
            projection._original_forward=forward
        for handle in self.handles:handle.remove()
        self.closed=True;self.context_saved=self.context;self.context=None
        try:
            require(not errors,'Actual owned class restoration')
            if not completed:return {'rank':self.rank,'mode':self.mode,'completed':False,'observers_restored':True}
            require(len(self.records)==4 and self.calls=={name:2 for name in TARGETS},'Both original chunks of q59/q58')
            for record in self.records.values():
                require(record['backward_completed'] and record['B_zero'] and set(record['tensors'])==({'X','Y_base','h','gO_B','gO_base','gI_base','A','W'} if record['part']==0 else {'X','Y_base','h','gO_B','gO_base','gI_base'}),'Complete unchanged source boundary gradients')
            from safetensors.torch import save_file
            directory=self.output/'q59-localization';directory.mkdir(exist_ok=False)
            path=directory/'rank3.safetensors';save_file(self.values,str(path))
            require(path.stat().st_size<=PAYLOAD_CAP,'Payload including headers512MiB')
            with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            metadata={'schema':'original_q59_q58_projection_observation_v1','rank':self.rank,'mode':self.mode,'step':self.context_saved,
                'payload':{'path':str(path.resolve()),'bytes':path.stat().st_size,'sha256':digest},'represented_value_bytes':self.bytes,
                'records':self.records,'source_inverses':self.source_inverses,'observers_restored':True,'completed':True,
                'mathematics':'Captured gO_B already includes original LoRA scaling; perchunk gB contribution = gO_B.reshape(-1,out).T @ h.reshape(-1,32). Original BF16 chunk accumulation order is not inferred.',
                'scope':'Diagnostic no_grad CPU copies and original Tensor gradient hooks. No new decode/contraction/update. No performance, absolute numerical or quality qualification.'}
            (directory/'rank3.json').write_text(json.dumps(metadata,indent=2)+'\n')
            return {'rank':self.rank,'mode':self.mode,'completed':True,'observers_restored':True,'payload':metadata['payload']}
        finally:
            self.values.clear();self.records.clear();self.handles.clear();self.projections.clear()
            self.methods.clear();self.patched.clear()


def install(policy,output,rank,mode,*,root_admitted=False):
    require(root_admitted is True and mode in ('control','candidate'),'Explicit root source/lease/cost admission')
    if rank!=3:return Disabled()
    import torch
    scope=Scope.__new__(Scope)
    try:
        Scope.__init__(scope,policy,output,rank,mode,torch)
        return scope
    except BaseException:
        if hasattr(scope,'patched'):scope.finish(False)
        raise


if __name__=='__main__':print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
