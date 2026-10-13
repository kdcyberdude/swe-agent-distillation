"""Warmup ablation: selected fused forward, unchanged native VJP."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
UPSTREAMS = HERE / 'large_sft_attention_ablation_upstreams.json'
UPSTREAMS_SHA = '552675a3f658b3e9e9442460a728c1e706efa4b6b3729489eb35da9a6b9049db'
LENGTHS = (32078,32101,32140,32142,32157,32212,32768)


def providers(torch):
    raw = UPSTREAMS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != UPSTREAMS_SHA:
        raise ValueError('Frozen ablation upstream manifest changed')
    for name, digest in json.loads(raw).items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen ablation upstream changed: '+name)
    result = []
    for filename in ('research/baseline32k-large-natural-attention-v1.py','large_sft_joined_pack_attention.py'):
        spec=importlib.util.spec_from_file_location('ablation_'+filename.replace('/','_'),HERE/filename)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        result.append(module.create(torch,enabled=True))
    return result


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit forward/backward ablation admission required')
    native, candidate = providers(torch)
    ledger=native.ledger
    ledger.update(ablation_forward_calls=0,ablation_backward_calls=0)
    def forward(q,k,v,window):
        result=candidate.forward(q,k,v,window);ledger['ablation_forward_calls']+=1;return result
    def vjp(q,k,v,go,window):
        result=native.vjp(q,k,v,go,window);ledger['ablation_backward_calls']+=1;return result
    return SimpleNamespace(**{**vars(native),'forward':forward,'vjp':vjp,
        'candidate_arithmetic':'Fused forward plus exact native dual-BF16 VJP; attribution ablation only',
        'numerical_qualified':False,'training_integration_ready':False})
