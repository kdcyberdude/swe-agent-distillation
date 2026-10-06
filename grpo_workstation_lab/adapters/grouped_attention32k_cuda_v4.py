"""No-model, 32k-KV tile comparison; this does not qualify a full32k policy backward."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import FunctionType
import torch
import gemma_tiled_efficient_training_v2 as reference
import gemma_tiled_efficient_training_v4 as grouped
import qat_bf16_context32k_backward_v2 as controls
from qat_load_probe import require_lease, verify_rank_gpu

R = controls.ROOT
IDENT = 'GROUPEDATTENTION32K_GPU4'
O = R/'grpo_workstation_lab/experiments'/IDENT
UNIT = 'grpo-lab-groupedattention32k_gpu4.service'


def create(name, value):
    with (O/name).open('x') as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n')


def gate():
    require_lease(controls.BASE)
    manifest_path = O/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['id'] == IDENT and manifest['no_model_weights'] is True
    for relative, digest in manifest['source_sha256'].items():
        assert hashlib.sha256((R/relative).read_bytes()).hexdigest() == digest, relative
    admission = json.loads((O/'parent_admission_v1.json').read_text())
    assert admission['manifest_sha256'] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    deadline = time.monotonic()+30
    while not (O/'parent_owned_v1.json').is_file() and time.monotonic() < deadline:
        time.sleep(.1)
    owner = json.loads((O/'parent_owned_v1.json').read_text())
    owner_gate = FunctionType(controls.original_owner_gate.__code__, {**controls.__dict__, 'UNIT':UNIT, 'RUN_ID':IDENT})
    owner_gate(manifest, owner)
    config = json.loads((controls.BASE/'config.json').read_text())['text_config']
    assert (config['num_attention_heads'],config['num_global_key_value_heads'],config['global_head_dim']) == (32,4,512)
    return manifest


def run():
    manifest = gate()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = verify_rank_gpu(rank)
    metadata = {'rank':rank, **identity, 'worker_pid':os.getpid(),
        'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'], 'kv_tokens':32768, 'query_tile_tokens':1024,
        'query_heads':32, 'kv_heads':4, 'head_dim':512, 'no_model_weights':True,
        'full_model_32k_backward_qualified':False, 'optimizer_steps':0}
    started = time.monotonic()
    create(f'rank_{rank}_started.json', {**metadata, 'utc':datetime.now(timezone.utc).isoformat()})
    try:
        torch.manual_seed(17+rank)
        q = torch.randn(1,32,1024,512, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1,4,32768,512, device='cuda', dtype=torch.float32, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        dy = torch.randn_like(q)
        torch.cuda.reset_peak_memory_stats(rank)
        expected = reference._attend(q,k,v,31744,0,None,512**-0.5)
        expected_grad = torch.autograd.grad(expected, (q,k,v), dy)
        expected = expected.detach()
        torch.cuda.synchronize(rank)
        reference_peak = torch.cuda.max_memory_allocated(rank)
        torch.cuda.reset_peak_memory_stats(rank)
        actual = grouped._attend(q,k,v,31744,0,None,512**-0.5)
        actual_grad = torch.autograd.grad(actual, (q,k,v), dy)
        torch.cuda.synchronize(rank)
        grouped_peak_with_reference_results = torch.cuda.max_memory_allocated(rank)
        errors = []
        for name, left, right in [('output',actual,expected), *[(name,left,right) for name,left,right in zip(('q_grad','k_grad','v_grad'),actual_grad,expected_grad)]]:
            difference = (left.float()-right.float()).abs()
            error = {'tensor':name, 'mean_abs':difference.mean().item(), 'max_abs':difference.max().item(),
                'finite':torch.isfinite(left).all().item() and torch.isfinite(right).all().item()}
            assert error['finite'] and error['mean_abs'] <= 3e-5 and error['max_abs'] <= 3e-4, error
            errors.append(error)
        create(f'rank_{rank}_result.json', {**metadata, 'status':'grouped_32k_KV_tile_forward_backward_pass',
            'errors':errors, 'elapsed_seconds':time.monotonic()-started,
            'reference_peak_allocated_bytes':reference_peak,
            'grouped_peak_with_reference_results_bytes':grouped_peak_with_reference_results,
            'memory_comparison_scope':'Not paired standalone peaks: grouped pass retains reference output and gradients.',
            'maximum_repeated_KV_tensor_bytes':1*8*32768*512*4,
            'previous_repeated_KV_tensor_bytes':4*8*32768*512*4})
    except Exception:
        create(f'rank_{rank}_failure.json', {**metadata, 'error':traceback.format_exc(limit=40),
            'elapsed_seconds':time.monotonic()-started})
        raise


if __name__ == '__main__':
    run()
