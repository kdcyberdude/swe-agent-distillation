"""vLLM adapter for qualified, counted Mirage BF16 projections only."""
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.v1.worker.gpu_worker import Worker

from inference_mirage_cuda import Projection
from mirage_projection import errors, fp64_reference


_STATES = {}


def matches(family,name,shape):
    if family=='e2b_mlp':
        return name.endswith(('.mlp.gate_up_proj','.mlp.down_proj')) and shape in (
            (12288,1536),(24576,1536),(1536,12288))
    if family=='31b_head_tp2':
        return (name=='lm_head' or name.endswith('.lm_head')) and shape==(131072,5376)
    if family=='qwen_mtp_fc':
        return (name=='fc' or name.endswith('.fc')) and shape==(5120,10240)
    return False


@torch.library.custom_op('adk_mirage::linear',mutates_args=('last_input',),device_types='cuda')
def mirage_linear(x:torch.Tensor,weight:torch.Tensor,last_input:torch.Tensor,key:str)->torch.Tensor:
    state=_STATES[key]
    # vLLM traces a dynamic token range with a larger example, then bypasses
    # shape guards for captured B1 calls. Select B1 inside the runtime op.
    if x.ndim==2 and x.shape[0]==1 and x.is_contiguous():
        return state['projection'](x,weight,last_input)
    return state['native'].apply(state['layer'],x)


@mirage_linear.register_fake
def fake_linear(x,weight,last_input,key):
    return x.new_empty((*x.shape[:-1],weight.shape[0]))


class MirageMethod(UnquantizedLinearMethod):
    def __init__(self,native,key,last_input):
        self.native,self.key,self.last_input=native,key,last_input

    def apply(self,layer,x,bias=None):
        if bias is not None:
            return self.native.apply(layer,x,bias)
        return mirage_linear(x,layer.weight,self.last_input,self.key)


class MirageWorker(Worker):
    def load_model(self,*,load_dummy_weights=False):
        spec_path=Path(os.environ['ADK_MIRAGE_SPEC'])
        spec=json.loads(spec_path.read_text())
        qualification=Path(spec['qualification'])
        if hashlib.sha256(qualification.read_bytes()).hexdigest()!=spec['qualification_sha256']:
            raise ValueError('Mirage operation qualification changed')
        qualified=json.loads(qualification.read_text())
        if not qualified['completed'] or qualified['minimum_cold_speedup']!=1.1:
            raise ValueError('Complete the unchanged numerical/cold-performance gate first')
        if self.lora_config is not None:
            raise ValueError('This comparison preserves the original checkpoints without adapters')
        super().load_model(load_dummy_weights=load_dummy_weights)
        device=torch.cuda.current_device()
        prop=torch.cuda.get_device_properties(device)
        target=prop.major*10+prop.minor
        self.mirage_uuid=str(prop.uuid).removeprefix('GPU-')
        self.mirage_states=[]
        self.mirage_libraries={}
        family=spec['family']
        model=self.get_model()
        if family=='qwen_mtp_fc':
            model=getattr(getattr(self.model_runner,'drafter',None),'model',None)
        if model is None:
            return
        selected=[r for r in qualified['selected'] if r['family']==family and r['target']==target]
        for name,layer in model.named_modules():
            native=getattr(layer,'quant_method',None)
            if not isinstance(native,(UnquantizedLinearMethod,UnquantizedEmbeddingMethod)):
                continue
            weight=getattr(layer,'weight',None)
            if weight is None or not matches(family,name,tuple(weight.shape)):
                continue
            choices=[r for r in selected if (r['output_n'],r['k'])==tuple(weight.shape)]
            if not choices:
                continue
            record=max(choices,key=lambda r:r['cold_speedup'])
            if record['cold_speedup']<1.1 or not record['numerical_passed']:
                raise ValueError('An unqualified operation cannot be used in a model run')
            if weight.dtype!=torch.bfloat16 or not weight.is_contiguous():
                raise ValueError('Only the original contiguous unquantized BF16 weights are eligible')
            library_key=(record['directory'],record['library'])
            if library_key not in self.mirage_libraries:
                self.mirage_libraries[library_key]=Projection(record['directory'],record)
            key=family+':'+name
            last=torch.empty((1,weight.shape[1]),dtype=weight.dtype,device=weight.device)
            state=dict(key=key,name=name,layer=layer,native=native,record=record,last_input=last,
                       projection=self.mirage_libraries[library_key])
            _STATES[key]=state
            layer.quant_method=MirageMethod(native,key,last)
            self.mirage_states.append(state)

    @torch.inference_mode()
    def mirage_report(self,directory,audit='0',only_uuids=''):
        before=time.monotonic_ns()
        if only_uuids and self.mirage_uuid not in only_uuids.split(','):
            return dict(uuid=self.mirage_uuid,skipped=True)
        torch.cuda.synchronize()
        root=Path(directory)/('gpu-'+self.mirage_uuid)
        root.mkdir(parents=True,exist_ok=False)
        hits={str(key):library.hits(torch.cuda.current_device()) for key,library in self.mirage_libraries.items()}
        rows=[]
        for state in self.mirage_states:
            row=dict(name=state['name'],shape=list(state['layer'].weight.shape),record=state['record'])
            if audit=='1':
                x=state['last_input'].clone()
                weight=state['layer'].weight
                native=state['native'].apply(state['layer'],x)
                candidate=state['projection'](x,weight,state['last_input'])
                reference=fp64_reference(x,weight)
                row.update(input_rms=x.double().square().mean().sqrt().item(),
                           native_error=errors(native,reference),candidate_error=errors(candidate,reference),
                           native_BF16_mismatches=(native!=candidate).sum().item())
                torch.save(dict(x=x.cpu(),native=native.cpu(),candidate=candidate.cpu(),reference=reference.cpu()),
                           root/(state['name']+'.pt'))
                if row['input_rms']==0 or any(row[key]['relative_l2']>.01 or
                        row[key]['max_error_over_reference_rms']>.1 for key in ('native_error','candidate_error')):
                    raise ValueError('Actual model input failed the frozen Mirage numerical gate')
            rows.append(row)
        result=dict(uuid=self.mirage_uuid,rank=self.parallel_config.rank,hits=hits,layers=rows,
                    before_ns=before,after_ns=time.monotonic_ns(),audit=audit=='1',
                    scope='Device kernel execution counters include graph replays; input snapshot is fused into the generated projection. Last eligible B1 inputs only. No quality or speed promotion from this report.')
        (root/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
