"""Warmup ablation: unchanged native forward, joined-pack VJP."""
from types import SimpleNamespace
import hashlib
from pathlib import Path
try:
    from . import large_sft_fused_fw_native_bw_attention as paired
except ImportError:
    import large_sft_fused_fw_native_bw_attention as paired

LENGTHS = paired.LENGTHS
PAIRED_SHA = '0208ddc15386c2a52655dea830219c29c1a787f8dfeb5b7657361ac3906deb03'


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit forward/backward ablation admission required')
    if hashlib.sha256(Path(paired.__file__).read_bytes()).hexdigest() != PAIRED_SHA:
        raise ValueError('Frozen paired ablation provider changed')
    native, candidate = paired.providers(torch)
    ledger=candidate.ledger
    ledger.update(ablation_forward_calls=0,ablation_backward_calls=0)
    def forward(q,k,v,window):
        result=native.forward(q,k,v,window);ledger['ablation_forward_calls']+=1;return result
    def vjp(q,k,v,go,window):
        result=candidate.vjp(q,k,v,go,window);ledger['ablation_backward_calls']+=1;return result
    return SimpleNamespace(**{**vars(candidate),'forward':forward,'vjp':vjp,
        'candidate_arithmetic':'Exact native forward plus joined-pack dual-BF16 VJP; attribution ablation only',
        'numerical_qualified':False,'training_integration_ready':False})
