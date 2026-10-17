"""Qualified Mirage FP8 products inside original Qwen vLLM quantization calls."""
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from vllm.model_executor.layers.quantization.utils import fp8_utils
from vllm.v1.worker.gpu_worker import Worker

from inference_mirage_fp8_graph import load


_STATES={}


def select(qualified,arch):
    if (not qualified['completed'] or qualified['minimum_cold_speedup']!=1.1 or
            not qualified.get('device_counter_snapshots_passed')):
        raise ValueError('Complete the instrumented numerical/cold/replay gate first')
    result={}
    for row in qualified['selected']:
        if row['arch']!=arch:continue
        if (not row['passed'] or not row['native_BF16_identical'] or not row.get('audit') or
                not row['finite'] or not row['cold_speedup']>=1.1 or any(not (row[name]['relative_l2']<=.01 and
                    row[name]['max_error_over_reference_rms']<=.1) for name in
                    ('native_error','candidate_error','fresh_stream_error','graph_replay_error'))):
            raise ValueError('An unqualified FP8 operation cannot enter the model')
        key=(row['m'],row['n'],row['k'])
        if key not in result or row['cold_speedup']>result[key]['cold_speedup']:result[key]=row
    return result


@torch.library.custom_op('adk_mirage_fp8::mm',mutates_args=('hits','last_a','last_scale'),device_types='cuda')
def mirage_mm(a:torch.Tensor,w:torch.Tensor,sa:torch.Tensor,sb:torch.Tensor,
              hits:torch.Tensor,last_a:torch.Tensor,last_scale:torch.Tensor,key:str)->torch.Tensor:
    state=_STATES[key];r=state['record']
    out=torch.empty((a.shape[0],w.shape[0]),device=a.device,dtype=torch.bfloat16)
    state['kernel'][(w.shape[0]//r['tile_n'],1,1)](out,a,w,sa,sb,hits,last_a,last_scale,
        num_warps=r['num_warps'],num_stages=r['num_stages'])
    return out


@mirage_mm.register_fake
def fake_mm(a,w,sa,sb,hits,last_a,last_scale,key):
    return torch.empty((a.shape[0],w.shape[0]),device=a.device,dtype=torch.bfloat16)


class QwenMirageWorker(Worker):
    def load_model(self,*,load_dummy_weights=False):
        if (self.parallel_config.tensor_parallel_size!=1 or self.parallel_config.pipeline_parallel_size!=6 or
                self.lora_config is not None or self.model_config.hf_text_config.hidden_size!=5120 or
                self.model_config.hf_text_config.num_hidden_layers!=64 or
                self.vllm_config.speculative_config.num_speculative_tokens!=4):
            raise ValueError('Preserve original Qwen TP1PP6/MTP4 without adapters')
        spec=json.loads(Path(os.environ['ADK_MIRAGE_SPEC']).read_text())
        path=Path(spec['qualification'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['qualification_sha256']:
            raise ValueError('Instrumented operation qualification changed')
        super().load_model(load_dummy_weights=load_dummy_weights)
        prop=torch.cuda.get_device_properties(torch.cuda.current_device());self.mirage_uuid=str(prop.uuid).removeprefix('GPU-')
        choices=select(json.loads(path.read_text()),prop.major*10+prop.minor)
        self.mirage_states=[];self.mirage_by_pointer={};self.mirage_before=None;kernels={}
        models=[('target',self.get_model())]
        draft=getattr(getattr(self.model_runner,'drafter',None),'model',None)
        if draft is not None:models.append(('draft',draft))
        for group,model in models:
            for name,layer in model.named_modules():
                if not name.endswith(('.mlp.gate_up_proj','.mlp.down_proj')):continue
                w=getattr(layer,'weight',None);scale=getattr(layer,'weight_scale_inv',None)
                if w is None or scale is None or w.dtype!=torch.float8_e4m3fn:continue
                for (m,n,k),record in choices.items():
                    if tuple(w.shape)!=(n,k) or (w.data_ptr(),m) in self.mirage_by_pointer:continue
                    if not w.is_contiguous() or scale.dtype!=torch.float32 or not scale.is_contiguous():
                        raise ValueError('Preserve original contiguous FP8 and FP32 block scales')
                    source=(record['directory'],record['source'])
                    if source not in kernels:kernels[source]=load(record['directory'],record)
                    key=f'{group}:{name}:m{m}'
                    state=dict(key=key,name=group+':'+name,weight=w,scale=scale,record=record,kernel=kernels[source],
                        expanded=scale.repeat_interleave(record['scale_repeats'],dim=0),
                        hits=torch.zeros(1,dtype=torch.int64,device=w.device),
                        last_a=torch.empty((m,k),dtype=w.dtype,device=w.device),
                        last_scale=torch.empty((m,k//128),dtype=torch.float32,device=w.device))
                    self.mirage_states.append(state);self.mirage_by_pointer[w.data_ptr(),m]=state;_STATES[key]=state
        if choices and not self.mirage_states:raise ValueError('No original Qwen MLP module bound to qualified Mirage')
        self.mirage_native=fp8_utils.w8a8_triton_block_scaled_mm
        fp8_utils.w8a8_triton_block_scaled_mm=self.fp8_mm

    def fp8_mm(self,a,w,sa,sb,block_size,output_dtype=torch.float16):
        state=self.mirage_by_pointer.get((w.data_ptr(),a.shape[0]))
        if state is None:return self.mirage_native(a,w,sa,sb,block_size,output_dtype)
        if (a.dtype!=torch.float8_e4m3fn or output_dtype!=torch.bfloat16 or block_size!=[128,128] or
                not a.is_contiguous() or sa.dtype!=torch.float32 or not sa.is_contiguous() or
                sb.data_ptr()!=state['scale'].data_ptr()):
            raise ValueError('Original native FP8 input/scale contract changed')
        return mirage_mm(a,w,sa,state['expanded'],state['hits'],state['last_a'],state['last_scale'],state['key'])

    @torch.inference_mode()
    def mirage_report(self,directory,audit='0',only_uuids=''):
        if only_uuids and self.mirage_uuid not in only_uuids.split(','):return dict(uuid=self.mirage_uuid,skipped=True)
        before=time.monotonic_ns();torch.cuda.synchronize();root=Path(directory)/('gpu-'+self.mirage_uuid);root.mkdir(parents=True,exist_ok=False)
        hits={s['key']:int(s['hits'].item()) for s in self.mirage_states}
        if self.mirage_before is None:self.mirage_before=hits.copy()
        rows=[];weights={}
        for state in self.mirage_states:
            r=state['record'];row=dict(name=state['key'],shape=[r['m'],r['n'],r['k']],record=r)
            if audit=='1' and hits[state['key']]>self.mirage_before[state['key']]:
                a,sa=state['last_a'].clone(),state['last_scale'].clone();w=state['weight'];scale=state['scale']
                native=self.mirage_native(a,w,sa,scale,[128,128],torch.bfloat16)
                candidate=mirage_mm(a,w,sa,state['expanded'],state['hits'],state['last_a'],state['last_scale'],state['key'])
                ci=torch.tensor([0,31,63,127,128,255,w.shape[0]-1],device=w.device)
                represented=a.float().double()*sa.double().repeat_interleave(128,dim=1)
                expected=represented@(w.float()[ci].double()*scale[ci//128].double().repeat_interleave(128,dim=1)).t()
                delta=candidate[:,ci].double()-expected
                error=dict(relative_l2=(delta.norm()/expected.norm().clamp_min(1e-30)).item(),
                    max_error_over_reference_rms=(delta.abs().max()/expected.square().mean().sqrt().clamp_min(1e-30)).item())
                pointer=w.data_ptr()
                if pointer not in weights:
                    weights[pointer]=dict(weight_sha256=hashlib.sha256(w.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                        scale_sha256=hashlib.sha256(scale.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
                row.update(native_BF16_identical=bool(torch.equal(native,candidate)),finite=bool(torch.isfinite(candidate).all()),
                    input_rms=represented.square().mean().sqrt().item(),candidate_error=error,weight=weights[pointer])
                torch.save(dict(a=a.cpu(),a_scale=sa.cpu(),native=native.cpu(),candidate=candidate.cpu(),reference=expected.cpu(),columns=ci.cpu()),
                    root/(state['key'].replace(':','_')+'.pt'))
                if not row['native_BF16_identical'] or not row['finite'] or error['relative_l2']>.01 or error['max_error_over_reference_rms']>.1:
                    raise ValueError('Actual model FP8 input failed native BF16/FP64 gate')
            rows.append(row)
        result=dict(uuid=self.mirage_uuid,rank=self.parallel_config.rank,hits=hits,layers=rows,
            before_ns=before,after_ns=time.monotonic_ns(),audit=audit=='1',
            scope='Per-layer/shape fused device counters include actual CUDA graph replays. Post-window snapshots audit only states with positive counts since before-window checkpoint. Original quantizer/scales/MTP/SSM untouched. No functional quality or speed promotion.')
        (root/'report.json').write_text(json.dumps(result,indent=2)+'\n');return result
