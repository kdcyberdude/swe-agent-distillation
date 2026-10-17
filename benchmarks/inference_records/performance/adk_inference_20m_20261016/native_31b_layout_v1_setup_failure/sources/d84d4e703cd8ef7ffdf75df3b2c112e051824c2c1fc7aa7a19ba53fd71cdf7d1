"""Exact-BF16 Mirage softcap inside unchanged Gemma31B QAT head/TP/PP."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import types

import torch
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.v1.worker.gpu_worker import Worker

from inference_mirage_softcap import Softcap
from mirage_projection import errors


_STATES={}


def select(qualified,arch):
    if not qualified['completed'] or qualified['minimum_cold_speedup']!=1.1:
        raise ValueError('Require completed exhaustive native/cold qualification')
    rows=[r for r in qualified['selected'] if r['arch']==arch]
    for row in rows:
        if (not row['passed'] or not row['cold_speedup']>=1.1 or row['finite_input_patterns']!=65280 or
                row['non_NaN_input_bit_mismatches'] or not row['NaN_masks_identical'] or
                row['fresh_stream_bit_mismatches'] or row['replay_bit_mismatches'] or row['replay_hits']!=1 or
                not row['snapshot_bits_exact'] or not row['replay_snapshot_bits_exact'] or
                any(not (row[k]['relative_l2']<=.01 and row[k]['max_error_over_reference_rms']<=.1)
                    for k in ('native_error','candidate_error'))):
            raise ValueError('Do not admit a numerically or performance unqualified softcap')
    return max(rows,key=lambda r:r['cold_speedup']) if rows else None


@torch.library.custom_op('adk_mirage_softcap::apply',mutates_args=('last',),device_types='cuda')
def softcap(x:torch.Tensor,last:torch.Tensor,key:str)->torch.Tensor:
    state=_STATES[key]
    if x.shape==(1,262144) and x.dtype==torch.bfloat16 and x.is_contiguous():
        return state['kernel'](x,last,state['record']['reciprocal'])
    return torch.tanh(x/30.)*30.


@softcap.register_fake
def fake_softcap(x,last,key):return torch.empty_like(x)


def forward(state):
    def apply(self,lm_head,hidden_states,embedding_bias=None,skip_gather=False):
        logits=hidden_states if self.logits_as_input else self._get_logits(hidden_states,lm_head,embedding_bias,skip_gather)
        if logits is not None:
            logits=softcap(logits,state['last'],state['key'])
            if self.scale!=1.:logits*=self.scale
        return logits
    return apply


class SoftcapMirageWorker(Worker):
    def load_model(self,*,load_dummy_weights=False):
        cfg=self.model_config.hf_text_config
        if (self.lora_config is not None or self.parallel_config.tensor_parallel_size!=2 or
                self.parallel_config.pipeline_parallel_size!=3 or self.model_config.quantization!='compressed-tensors' or
                cfg.hidden_size!=5376 or cfg.vocab_size!=262144 or cfg.final_logit_softcapping!=30. or
                self.model_config.dtype!=torch.bfloat16):
            raise ValueError('Preserve original Gemma31B QAT TP2PP3/BF16 without adapters')
        spec=json.loads(Path(os.environ['ADK_MIRAGE_SPEC']).read_text());path=Path(spec['qualification'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['qualification_sha256']:raise ValueError('Qualification changed')
        qualified=json.loads(path.read_text())
        if hashlib.sha256(inspect.getsource(LogitsProcessor.forward).encode()).hexdigest()!=qualified['native_source_sha256']:
            raise ValueError('Native softcap implementation changed')
        super().load_model(load_dummy_weights=load_dummy_weights)
        device=torch.cuda.current_device();prop=torch.cuda.get_device_properties(device)
        self.mirage_uuid=str(prop.uuid).removeprefix('GPU-');self.mirage_states=[]
        record=select(qualified,prop.major*10+prop.minor)
        self.mirage_kernel=Softcap('/mirage',json.loads(Path('/mirage/completion.json').read_text())) if record else None
        if record:
            for name,layer in self.get_model().named_modules():
                if type(layer) is not LogitsProcessor or layer.soft_cap!=30. or layer.scale!=1.:continue
                state=dict(key=name,record=record,kernel=self.mirage_kernel,
                    last=torch.empty((1,262144),dtype=torch.bfloat16,device=device))
                _STATES[name]=state;self.mirage_states.append(state);layer.forward=types.MethodType(forward(state),layer)

    @torch.inference_mode()
    def mirage_report(self,directory,audit='0',only_uuids=''):
        if only_uuids and self.mirage_uuid not in only_uuids.split(','):return dict(uuid=self.mirage_uuid,skipped=True)
        before=time.monotonic_ns();torch.cuda.synchronize();root=Path(directory)/('gpu-'+self.mirage_uuid);root.mkdir(parents=True,exist_ok=False)
        hits={'softcap':self.mirage_kernel.hits(torch.cuda.current_device())} if self.mirage_kernel else {};rows=[]
        for state in self.mirage_states:
            row=dict(name=state['key'],shape=[1,262144],record=state['record'])
            if audit=='1':
                x=state['last'].clone();native=torch.tanh(x/30.)*30.;candidate=state['kernel'](x,state['last'],state['record']['reciprocal'])
                reference=torch.tanh((x.double()/30.).to(torch.bfloat16).double()).to(torch.bfloat16).double()*30.
                row.update(native_BF16_identical=bool(torch.equal(native.view(torch.int16),candidate.view(torch.int16))),
                    finite=bool(torch.isfinite(x).all() and torch.isfinite(candidate).all()),candidate_error=errors(candidate,reference))
                torch.save(dict(x=x.cpu(),native=native.cpu(),candidate=candidate.cpu(),reference=reference.cpu()),root/'actual_logits.pt')
                if (not row['native_BF16_identical'] or not row['finite'] or row['candidate_error']['relative_l2']>.01 or
                        row['candidate_error']['max_error_over_reference_rms']>.1):raise ValueError('Actual logits failed frozen native/F64 gate')
            rows.append(row)
        result=dict(uuid=self.mirage_uuid,rank=self.parallel_config.rank,layers=rows,hits=hits,audit=audit=='1',
            before_ns=before,after_ns=time.monotonic_ns(),scope='Only eligible B1 BF16 cap30 softcap replaced by exact unary chain. PackedQAT/head/communication/sampling unchanged. Device counters observe graph replay; first-row actual logits snapshot. No model quality or speed promotion.')
        (root/'report.json').write_text(json.dumps(result,indent=2)+'\n');return result
