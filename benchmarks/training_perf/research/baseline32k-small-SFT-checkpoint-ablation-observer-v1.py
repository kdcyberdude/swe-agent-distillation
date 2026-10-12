"""Bounded metadata only; original checkpoints plus one measured early-stop ablation."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

class StoppedBeforeMeasuredAdam(Exception):pass

class Observer:
    def __init__(self,torch,plan,output,rank,helper):
        self.torch,self.plan,self.output,self.rank,self.helper=torch,plan,output,rank,helper
        self.repetition=None;self.phase=ContextVar('checkpoint_phase',default='outside')
        self.rows=[];self.overflow=False;self.restores=[];self.producers={};self.initial_sha=None

    def add(self,**row):
        if len(self.rows)<2048:self.rows.append(dict(repetition=self.repetition,phase=self.phase.get(),**row))
        else:self.overflow=True

    def shared(self,mapping):
        if mapping is None:return None
        result=dict(mapping_id=id(mapping),entries={})
        for kind,pair in mapping.items():
            result['entries'][kind]=dict(producer=self.producers.get((kind,tuple(id(t) for t in pair))),
                tensors=[dict(identity=id(t),shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),
                    requires_grad=bool(t.requires_grad),version=t._version) for t in pair])
        return result

    @contextmanager
    def context(self,layer,phase):
        token=self.phase.set(phase);error=None;self.add(event='checkpoint_entry',layer=layer)
        try:yield
        except BaseException as failure:error=type(failure).__name__;raise
        finally:
            self.add(event='checkpoint_exit',layer=layer,error=error)
            self.phase.reset(token)

    def install(self,text):
        self.helper.require(not self.restores and len(text.layers)==35,'One original35-layer checkpoint installation')
        for layer in text.layers:
            index=int(layer.layer_idx);old=layer._gradient_checkpointing_func
            self.helper.require(old.keywords.get('use_reentrant') is False and 'context_fn' not in old.keywords,
                'Original nonreentrant checkpoint with default contexts')
            had='_gradient_checkpointing_func' in vars(layer)
            def checkpoint(*args,_old=old,_index=index,**kwargs):
                self.helper.require('context_fn' not in kwargs,'Original caller has no competing context')
                return _old(*args,context_fn=lambda:(self.context(_index,'forward'),self.context(_index,'recompute')),**kwargs)
            layer._gradient_checkpointing_func=checkpoint
            self.restores.append((layer,'_gradient_checkpointing_func',had,old,checkpoint))
            attention=layer.self_attn;original=attention.forward;had='forward' in vars(attention)
            def forward(*args,_old=original,_attention=attention,_index=index,**kwargs):
                mapping=kwargs.get('shared_kv_states');error=None
                self.add(event='attention_entry',layer=_index,is_reader=bool(_attention.is_kv_shared_layer),
                    is_writer=bool(_attention.store_full_length_kv),shared=self.shared(mapping))
                try:return _old(*args,**kwargs)
                except BaseException as failure:error=type(failure).__name__;raise
                finally:
                    if _attention.store_full_length_kv and mapping is not None:
                        pair=mapping.get(_attention.layer_type)
                        if pair is not None:self.producers[(_attention.layer_type,tuple(id(t) for t in pair))]=_index
                    self.add(event='attention_exit',layer=_index,error=error,shared=self.shared(mapping))
            attention.forward=forward;self.restores.append((attention,'forward',had,original,forward))

    def begin(self,repetition):self.repetition=repetition

    @contextmanager
    def forward_context(self):
        if self.repetition==1:
            from torch.utils.checkpoint import set_checkpoint_early_stop
            context=set_checkpoint_early_stop(False)
        else:context=nullcontext()
        with context:yield

    def preclip(self,parameters,names,saved_gradients,gradient_sha,norm,losses,world,rows,initial_sha):
        if self.repetition!=1:return
        self.helper.require(len(parameters)==len(names)==len(saved_gradients)==100
            and initial_sha==self.plan['baseline']['initial_adapter_sha256'][self.rank],
            'All100 original reduced/preclip gradients and initial adapters')
        from safetensors.torch import save_file
        save_file(saved_gradients,str(self.output/f'rank{self.rank}.gradients.safetensors'))
        row=dict(repetition=1,warmup=False,preclip=True,optimizer_step=0,gradient_sha256=gradient_sha,
            adapter_grad_norm=norm,global_loss_contribution=sum(losses)/world,
            initial_adapter_sha256=initial_sha,parameter_names=names,finite_gradient_count=100)
        self.helper.write(self.output/f'rank{self.rank}.json',dict(rank=self.rank,rows=rows+[row]))
        raise StoppedBeforeMeasuredAdam()

    def close(self):
        errors=[]
        for obj,name,had,original,replacement in reversed(self.restores):
            if getattr(obj,name) is not replacement:errors.append(name+' changed')
            if had:setattr(obj,name,original)
            else:delattr(obj,name)
        self.restores.clear()
        value=dict(rank=self.rank,repetition=self.repetition,rows=self.rows,overflow=self.overflow,
            capture_complete=not self.overflow,restoration_errors=errors,
            early_stop_disabled_only_measured=True,measured_Adam_steps=0,tensor_payload_copies=0,
            tensor_identity_is_not_value_equality=True,numerical_qualified=False,quality_qualified=False)
        self.helper.write(self.output/f'rank{self.rank}.checkpoint-provenance.json',value)
        self.helper.require(not errors,'Owned instance checkpoint/attention restoration')
        return value
