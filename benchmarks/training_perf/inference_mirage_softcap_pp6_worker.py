"""Unqualified PP6 port of the already qualified exact-BF16 Mirage softcap."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import types

import torch
from vllm.v1.worker.gpu_worker import Worker

import inference_mirage_softcap_adk_worker as original


def validate(model,parallel,cache,lora):
    c=model.hf_text_config
    if (lora is not None or (parallel.tensor_parallel_size,parallel.pipeline_parallel_size,parallel.data_parallel_size)!=(1,6,1) or
            model.quantization!='compressed-tensors' or model.dtype!=torch.bfloat16 or model.max_model_len!=32768 or
            (c.hidden_size,c.num_hidden_layers,c.vocab_size,c.final_logit_softcapping)!=(5376,60,262144,30.) or
            cache.cache_dtype!='auto' or cache.kv_sharing_fast_prefill):
        raise ValueError('Preserve original32K Gemma31B QAT TP1PP6/BF16/KVauto without adapters or fastprefill')


def routed(owner,native,optimized):
    def forward(self,*args,**kwargs):
        return (optimized if owner.mirage_softcap_enabled else native)(*args,**kwargs)
    return forward


class PP6SoftcapMirageWorker(original.SoftcapMirageWorker):
    def load_model(self,*,load_dummy_weights=False):
        validate(self.model_config,self.parallel_config,self.cache_config,self.lora_config)
        spec=json.loads(Path(os.environ['ADK_MIRAGE_SPEC']).read_text());path=Path(spec['qualification'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['qualification_sha256']:raise ValueError('Qualification changed')
        qualified=json.loads(path.read_text())
        if hashlib.sha256(inspect.getsource(original.LogitsProcessor.forward).encode()).hexdigest()!=qualified['native_source_sha256']:
            raise ValueError('Native softcap implementation changed')
        Worker.load_model(self,load_dummy_weights=load_dummy_weights)
        device=torch.cuda.current_device();prop=torch.cuda.get_device_properties(device)
        self.mirage_uuid=str(prop.uuid).removeprefix('GPU-');self.mirage_states=[];self.mirage_softcap_enabled=False
        record=original.select(qualified,prop.major*10+prop.minor) if self.parallel_config.rank==5 else None
        self.mirage_kernel=original.Softcap('/mirage',json.loads(Path('/mirage/completion.json').read_text())) if record else None
        if record:
            for name,layer in self.get_model().named_modules():
                if type(layer) is not original.LogitsProcessor or layer.soft_cap!=30. or layer.scale!=1.:continue
                state=dict(key=name,record=record,kernel=self.mirage_kernel,last=torch.empty((1,262144),dtype=torch.bfloat16,device=device))
                original._STATES[name]=state;self.mirage_states.append(state)
                optimized=types.MethodType(original.forward(state),layer)
                layer.forward=types.MethodType(routed(self,layer.forward,optimized),layer)
        if self.parallel_config.rank==5 and len(self.mirage_states)!=1:
            raise ValueError('Require one qualified output-stage softcap')

    def mirage_softcap_set(self,enabled):
        if type(enabled) is not bool:raise ValueError('Use an explicit boolean selector')
        torch.cuda.synchronize();self.mirage_softcap_enabled=enabled
        hits=self.mirage_kernel.hits(torch.cuda.current_device()) if self.mirage_kernel else 0
        return dict(uuid=self.mirage_uuid,rank=self.parallel_config.rank,enabled=enabled,
            worker_class=type(self).__name__,eligible_layers=len(self.mirage_states),hits=hits,
            scope='Selector request only. Native-zero/candidate-positive device deltas and exact paired outputs must prove effective switching under the actual compiled runtime.')
