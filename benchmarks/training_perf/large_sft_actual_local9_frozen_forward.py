"""Causal control: exact4090 frozen forward values with unchanged5090 backward.

Every reused value requires identical represented input bytes and descriptor.
A cache miss stops the diagnostic; no substitution for a different input.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys

try:
    from . import large_sft_actual_local9_architecture_probe as parent
except ImportError:
    import large_sft_actual_local9_architecture_probe as parent

base=parent.actual.base


class Store:
    def __init__(self,torch,output,reference=None,cap=8*2**30):
        self.torch,self.output,self.reference,self.cap=torch,output,reference,cap
        self.records={};self.loaded={};self.bytes=0;self.hits=0;self.misses=0;self.calls=0
        self.capture=reference is None
        if reference is not None:
            assert base.sha(reference['path'])==reference['sha256']
            saved=base.read(reference['path']);assert saved['complete'] and saved['capture']
            self.records={row['key']:row for row in saved['records']}
            assert len(self.records)==len(saved['records']) and saved['tensor_bytes']<=cap

    def tensors(self,record):
        from safetensors.torch import load_file
        key=record['key']
        if key not in self.loaded:
            assert base.sha(record['path'])==record['sha256']
            self.loaded[key]=load_file(record['path'])
        return self.loaded[key]

    def operation(self,original,inputs,spec):
        torch=self.torch
        assert spec['layer']==9 and inputs.dtype==torch.bfloat16 and inputs.is_contiguous()
        descriptor=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        width=inputs.shape[-1];cpu=inputs.detach().cpu().contiguous().view(-1,width)
        value=original(inputs,spec) if self.capture else None
        represented=value.detach().cpu().contiguous().view(-1,spec['shape'][0]) if self.capture else None
        pieces=[];self.calls+=1
        for start in range(0,cpu.shape[0],1024):
            chunk=cpu[start:start+1024]
            digest=hashlib.sha256(chunk.view(torch.uint8).numpy().tobytes()).hexdigest()
            key=hashlib.sha256(f'{descriptor}:{list(chunk.shape)}:{digest}'.encode()).hexdigest()
            if key not in self.records:
                if not self.capture:
                    self.misses+=1
                    from safetensors.torch import save_file
                    path=self.output/'frozen_forward_miss.safetensors';assert not path.exists()
                    save_file({'actual_input':chunk},str(path))
                    base.write(self.output/'frozen_forward_miss.json',dict(stem=spec['stem'],shape=list(chunk.shape),
                        input_sha256=digest,start_in_call=start,path=str(path),sha256=base.sha(path)))
                    raise AssertionError('No exact represented native forward input in retained cache')
                result=represented[start:start+1024]
                size=(chunk.numel()+result.numel())*chunk.element_size()
                assert self.bytes+size<=self.cap,'Frozen forward retained-byte cap'
                directory=self.output/'frozen_forward';directory.mkdir(exist_ok=True)
                path=directory/f'{len(self.records):03d}.safetensors'
                from safetensors.torch import save_file
                assert not path.exists();save_file({'input':chunk.contiguous(),'output':result.contiguous()},str(path))
                self.records[key]=dict(key=key,descriptor_sha256=descriptor,stem=spec['stem'],
                    input_sha256=digest,path=str(path),sha256=base.sha(path),tensor_bytes=size)
                self.bytes+=size;self.publish(False)
            else:
                self.hits+=1;stored=self.tensors(self.records[key])
                assert torch.equal(chunk.view(torch.int16),stored['input'].view(torch.int16))
                if self.capture:assert torch.equal(represented[start:start+1024].view(torch.int16),stored['output'].view(torch.int16))
            if not self.capture:
                stored=self.tensors(self.records[key])
                assert torch.equal(chunk.view(torch.int16),stored['input'].view(torch.int16))
                pieces.append(stored['output'].to(device=inputs.device))
        if self.capture:return value
        return torch.cat(pieces).reshape(*inputs.shape[:-1],spec['shape'][0])

    def publish(self,complete):
        if not self.output.exists():return
        base.write(self.output/'frozen_forward_cache.json',dict(capture=self.capture,complete=complete,
            records=list(self.records.values()),tensor_bytes=self.bytes,cap_bytes=self.cap,
            calls=self.calls,hits=self.hits,misses=self.misses,reference=self.reference,
            exact_represented_input_required=True,backward_changed=False,MFU_qualified=False))


@contextmanager
def binding(native,store):
    original=native._native_forward
    def forward(inputs,spec):return store.operation(original,inputs,spec)
    native._native_forward=forward
    try:yield
    finally:
        assert native._native_forward is forward;native._native_forward=original


def run(plan,output):
    import torch
    assert not torch.cuda.is_initialized()
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    import qat_actor_native_marlin_linear_v4 as native
    mode=plan['frozen_forward_mode'];assert mode in ('capture','replay')
    assert plan['physical_gpu']==(2 if mode=='capture' else 0)
    reference=plan.get('frozen_forward_reference');assert (reference is None)==(mode=='capture')
    store=Store(torch,output,reference)
    try:
        with binding(native,store):return parent.run(plan,output)
    finally:
        path=output/'result.json';report=base.read(path) if path.exists() else {}
        store.publish(bool(report.get('complete')) and not store.misses)
        if path.exists():
            report.update(frozen_forward_cache='frozen_forward_cache.json',frozen_forward_mode=mode,
                frozen_forward_hook_restored=True,original_backward_unchanged=True)
            base.write(path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
