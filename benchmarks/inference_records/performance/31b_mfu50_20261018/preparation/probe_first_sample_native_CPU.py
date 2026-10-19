"""Exercise installed ModelRunner.sample and real row gather around CPU captures."""
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from vllm.v1.worker.gpu.model_runner import GPUModelRunner as ModelRunner
from inference_31b_first_sample_capture import FirstSampleCaptureWitness,finish,install
from inference_31b_mtp4_worker import FourDraftWorkerExtension


class Model:
    def __init__(self,dtype): self.dtype=dtype
    def compute_logits(self,h):
        self.received=h
        self.native_value=h[:,:1].to(self.dtype).expand(len(h),262144)
        return self.native_value


class Sampler:
    def __init__(self):
        self.output=SimpleNamespace(num_sampled=torch.tensor([1,1]),num_rejected=torch.tensor([0,0]))
        self.calls=[]
    def __call__(self,logits,batch,*args):
        self.calls.append((logits,batch,args))
        return self.output


def run():
    assert issubclass(FirstSampleCaptureWitness,FourDraftWorkerExtension)
    assert hashlib.sha256(Path(inspect.getfile(ModelRunner)).read_bytes()).hexdigest()=='174c93db921c23cf0396eee4764be25b2bd2d4b6a06e9fa41ce3598b884ce8ce'
    cases=[]
    for drafts,dtype in ((0,torch.bfloat16),(4,torch.bfloat16),(0,torch.float32),(4,torch.float32)):
        runner=ModelRunner.__new__(ModelRunner)
        runner.model=Model(dtype);runner.batch_sharder=None
        runner.sampler=Sampler();runner.rejection_sampler=Sampler() if drafts else None
        runner.speculator=SimpleNamespace(draft_logits=object())
        chosen=runner.rejection_sampler if drafts else runner.sampler
        b=SimpleNamespace(num_reqs=2,req_ids=['first','decode'],cu_num_logits_np=np.array([0,1,drafts+2]),
            is_prefilling_np=np.array([True,False]),num_computed_prefill_tokens_np=np.array([8192,64]),
            num_scheduled_tokens=np.array([1,drafts+1]),prefill_len_np=np.array([8193,64]),
            logits_indices=torch.tensor([0]+list(range(9-drafts,10))),num_draft_tokens=drafts)
        h=torch.arange(10*5376).reshape(10,5376).to(torch.bfloat16)
        original_sample=runner.sample;original_logits=runner.model.compute_logits
        folder=Path('/tmp')/f'capture{drafts}_{dtype}'
        install(runner,folder,phase_reader=lambda:'serial_before')
        rng=torch.get_rng_state().clone()
        out,counts,rejected=runner.sample(h,b,None)
        assert out is chosen.output and counts is chosen.output.num_sampled and rejected is chosen.output.num_rejected
        assert len(chosen.calls)==1 and chosen.calls[0][0] is runner.model.native_value and chosen.calls[0][1] is b
        assert torch.equal(runner.model.received,h[b.logits_indices]) and torch.equal(rng,torch.get_rng_state())
        proof=finish(runner)
        assert proof['counts']==dict(serial_before=1,isolated6=0) and proof['native_methods_restored']
        assert runner.sample==original_sample and runner.model.compute_logits==original_logits
        record=proof['records'][0]; file=folder/record['file']
        assert hashlib.sha256(file.read_bytes()).hexdigest()==record['sha256']
        tensors=load_file(file)
        assert torch.equal(tensors['hidden_states'],h[b.logits_indices])
        assert torch.equal(tensors['selected_logits'],runner.model.native_value[:1])
        if drafts: assert chosen.calls[0][2]==(runner.speculator.draft_logits,)
        cases.append(dict(drafts=drafts,logits_dtype=str(dtype),actual_native_sample_executed=True,native_row_gather_exact=True,
            exact_native_output_and_count_objects=True,RNG_unchanged=True,actual_capture_bytes_rehashed=True))
    assert not torch.cuda.is_initialized()
    return dict(CPU_only=True,GPU_devices=0,model_startups=0,cases=cases,
        native_sample_sha256=hashlib.sha256(inspect.getsource(ModelRunner.sample).encode()).hexdigest(),
        scope='Actual installed sampler dispatch and row gather with CPU tensors and fake head/sampler. No CUDA/distributed/model-quality or performance proof.')


if __name__=='__main__':print(json.dumps(run()))
