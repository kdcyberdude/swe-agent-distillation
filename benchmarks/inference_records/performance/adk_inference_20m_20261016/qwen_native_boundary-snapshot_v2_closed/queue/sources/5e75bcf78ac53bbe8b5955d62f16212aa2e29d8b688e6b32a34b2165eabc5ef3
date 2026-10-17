"""Passive native parameter fingerprints and final-head input/output snapshots."""
import hashlib
import json
from pathlib import Path
import time

import torch
from vllm.v1.worker.gpu_worker import Worker


def capture_logits(original,state,hidden_states,*args,metadata=None,**kwargs):
    output=original(hidden_states,*args,**kwargs)
    if state['armed']:
        if (output is None or hidden_states.ndim!=2 or output.ndim!=2 or
                not 1<=hidden_states.shape[0]<=6 or output.shape[0]!=hidden_states.shape[0] or len(state['captures'])>=32):
            raise ValueError('Bounded snapshot requires at most32 head calls of one to six rows')
        if hidden_states.is_cuda and torch.cuda.is_current_stream_capturing():
            raise ValueError('Arm native snapshot only after startup graph capture')
        state['captures'].append(dict(hidden=hidden_states.detach().clone(),logits=output.detach().clone(),metadata=metadata() if metadata else {}))
    return output


class NativeSnapshotWorker(Worker):
    def load_model(self,*,load_dummy_weights=False):
        if (self.parallel_config.tensor_parallel_size!=1 or self.parallel_config.pipeline_parallel_size!=6 or
                self.lora_config is not None or self.model_config.hf_text_config.hidden_size!=5120 or
                self.vllm_config.speculative_config.num_speculative_tokens!=4):
            raise ValueError('Preserve original Qwen TP1PP6/MTP4 without adapters')
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.native_snapshot=dict(armed=False,captures=[])
        if self.parallel_config.rank==5:
            model=self.get_model();original=model.compute_logits
            def metadata():
                batch=self.model_runner.input_batch;n=batch.num_reqs
                return dict(req_ids=list(batch.req_ids),num_prompt_tokens=batch.num_prompt_tokens[:n].tolist(),
                    num_computed_tokens=batch.num_computed_tokens_cpu[:n].tolist(),num_tokens_no_spec=batch.num_tokens_no_spec[:n].tolist())
            def compute(hidden_states,*args,**kwargs):
                return capture_logits(original,self.native_snapshot,hidden_states,*args,metadata=metadata,**kwargs)
            model.compute_logits=compute

    def native_snapshot_arm(self):
        if self.native_snapshot['captures']:raise ValueError('Do not overwrite retained native snapshots')
        self.native_snapshot['armed']=self.parallel_config.rank==5
        return dict(rank=self.parallel_config.rank,armed=self.native_snapshot['armed'])

    @torch.inference_mode()
    def native_snapshot_report(self,directory):
        began=time.monotonic_ns();torch.cuda.synchronize();prop=torch.cuda.get_device_properties(torch.cuda.current_device())
        root=Path(directory)/('gpu-'+str(prop.uuid).removeprefix('GPU-'));root.mkdir(parents=True,exist_ok=False)
        models=[('target',self.get_model())];draft=getattr(getattr(self.model_runner,'drafter',None),'model',None)
        if draft is not None:models.append(('draft',draft))
        parameters={}
        for group,model in models:
            for name,parameter in model.named_parameters():
                raw=parameter.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
                parameters[group+':'+name]=dict(shape=list(parameter.shape),dtype=str(parameter.dtype),
                    stride=list(parameter.stride()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        if not parameters:raise ValueError('Missing native parameter fingerprints')
        snapshot=self.native_snapshot;heads=[];snapshot['armed']=False
        if self.parallel_config.rank==5:
            if not snapshot['captures']:raise ValueError('Missing actual native head snapshots')
            model=self.get_model();model=getattr(model,'language_model',model);weight=model.lm_head.weight
            processor=model.logits_processor
            if (weight.dtype!=torch.bfloat16 or getattr(processor,'scale',1.)!=1. or
                    getattr(processor,'soft_cap',None) is not None):
                raise ValueError('Head reference requires original unscaled BF16 linear logits')
            for i,capture in enumerate(snapshot['captures']):
                hidden,logits=capture['hidden'],capture['logits'];columns=torch.tensor([0,31,63,127,128,255,logits.shape[1]-1],device=hidden.device)
                reference=hidden.double()@weight[columns].double().t();actual=logits[:,columns].double();delta=actual-reference
                filename=f'head{i:02d}.pt';head=dict(call=i,file=filename,metadata=capture['metadata'],hidden_shape=list(hidden.shape),hidden_dtype=str(hidden.dtype),logits_shape=list(logits.shape),logits_dtype=str(logits.dtype),
                    hidden_sha256=hashlib.sha256(hidden.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                    logits_sha256=hashlib.sha256(logits.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                    finite=bool(torch.isfinite(logits).all()),reference_relative_l2=(delta.norm()/reference.norm().clamp_min(1e-30)).item(),
                    reference_max_error_over_rms=(delta.abs().max()/reference.square().mean().sqrt().clamp_min(1e-30)).item())
                torch.save(dict(hidden=hidden.cpu(),logits=logits.cpu(),reference=reference.cpu(),columns=columns.cpu()),root/filename);heads.append(head)
        result=dict(uuid=str(prop.uuid).removeprefix('GPU-'),rank=self.parallel_config.rank,arch=prop.major*10+prop.minor,
            parameters=parameters,heads=heads,before_ns=began,after_ns=time.monotonic_ns(),
            scope='Native arithmetic unchanged. Retain ALL head calls/rows during the single armed request, including intermediate prefill. Generated-token identity requires matching raw logits to API reply before comparing engines. Parameter hashes and seven-column FP64 references run after the request.')
        (root/'report.json').write_text(json.dumps(result,indent=2)+'\n');return dict(uuid=result['uuid'],rank=result['rank'],head_calls=len(heads))
