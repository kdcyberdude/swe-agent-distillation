"""Bounded full32768 Q/K/V attention backward isolation, without model weights."""

from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType, SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint
import gemma_tiled_efficient_training_v5 as attention
import gemma_tiled_efficient_training_v7 as bounded
import qat_bf16_context32k_backward_v5 as controls
from qat_load_probe import require_lease, verify_rank_gpu

R = controls.ROOT
IDENT = 'FULLATTENTION32K_GPU9'
O = R/'grpo_workstation_lab/experiments'/IDENT
UNIT = 'grpo-lab-fullattention32k_gpu9.service'


def create(name,value):
    with (O/name).open('x') as handle:
        json.dump(value,handle,indent=2)


def gate():
    require_lease(controls.BASE)
    path = O/'manifest.json'
    manifest = json.loads(path.read_text())
    assert manifest['id'] == IDENT and manifest['no_model_weights'] is True
    for relative,digest in manifest['source_sha256'].items():
        assert hashlib.sha256((R/relative).read_bytes()).hexdigest() == digest,relative
    assert json.loads((O/'parent_admission_v1.json').read_text())['manifest_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    deadline = time.monotonic()+30
    while not (O/'parent_owned_v1.json').is_file() and time.monotonic() < deadline: time.sleep(.1)
    owner = json.loads((O/'parent_owned_v1.json').read_text())
    FunctionType(controls.original_owner_gate.__code__,{**controls.__dict__,'UNIT':UNIT,'RUN_ID':IDENT})(manifest,owner)
    return manifest


def run():
    manifest = gate()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = verify_rank_gpu(rank)
    metadata = {'rank':rank,**identity,'worker_pid':os.getpid(),
        'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'],'query_tokens':32768,'kv_tokens':32768,
        'query_heads':32,'kv_heads':4,'head_dim':512,'no_model_weights':True,
        'full_model_32k_backward_qualified':False,'optimizer_steps':0}
    create(f'rank_{rank}_started.json',metadata)
    started = time.monotonic()
    try:
        torch.manual_seed(17+rank)
        q = torch.randn(1,32,32768,512,device='cuda',dtype=torch.bfloat16,requires_grad=True)
        k = torch.randn(1,4,32768,512,device='cuda',dtype=torch.bfloat16,requires_grad=True)
        v = torch.randn_like(k,requires_grad=True)
        dy = torch.randn(1,32768,32,512,device='cuda',dtype=torch.bfloat16)
        module = SimpleNamespace(sliding_window=None,num_key_value_groups=8,is_causal=True)
        def layer(query,key,value):
            return selected.tiled_attention_forward(module,query,key,value,
                attention.TrainingMask(32768,None),scaling=512**-.5,is_causal=True)[0]
        cases,baseline,errors = [],None,[]
        for label,selected in [('original_block_backward5',attention),('CPU_accumulated_four_head_backward7',bounded)]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(rank)
            initial = torch.cuda.memory_allocated(rank)
            with controls.old.activation_storage_context('cpu'):
                output = checkpoint(layer,q,k,v,use_reentrant=False,preserve_rng_state=False)
            forward_peak = torch.cuda.max_memory_allocated(rank)
            context = nullcontext()
            with context:
                gradients = torch.autograd.grad(output,(q,k,v),dy)
            torch.cuda.synchronize(rank)
            values = [output.detach().cpu(),*[gradient.detach().cpu() for gradient in gradients]]
            assert all(torch.isfinite(value).all() and torch.count_nonzero(value) for value in values)
            cases.append({'label':label,'initial_allocated_bytes':initial,
                'forward_peak_allocated_bytes':forward_peak,'cycle_peak_allocated_bytes':torch.cuda.max_memory_allocated(rank),
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(rank)})
            if baseline is None:
                baseline = values
            else:
                for name,left,right in zip(('output','q_grad','k_grad','v_grad'),values,baseline):
                    diff = (left.float()-right.float()).abs()
                    error = {'case':label,'tensor':name,'mean_abs':diff.mean().item(),'max_abs':diff.max().item(),'finite':True}
                    error['previous_fixed_threshold_pass'] = error['mean_abs'] <=3e-5 and error['max_abs'] <=3e-4
                    indices = torch.nonzero(left.flatten() != right.flatten()).flatten()
                    error['changed_values'] = indices.numel()
                    if indices.numel():
                        left_values = left.flatten().index_select(0,indices)
                        right_values = right.flatten().index_select(0,indices)
                        error['maximum_BF16_bit_steps'] = int((left_values.view(torch.int16).to(torch.int32)-right_values.view(torch.int16).to(torch.int32)).abs().max())
                        signed = left_values.float()-right_values.float()
                        order = torch.argsort(signed.abs(),descending=True)[:10]
                        error['maximum_mismatch_examples'] = [
                            {'flat_index':int(indices[i]),'candidate':float(left_values[i]),
                             'original':float(right_values[i]),'signed_delta':float(signed[i]),
                             'BF16_bit_steps':int((left_values[i].view(torch.int16).to(torch.int32)-right_values[i].view(torch.int16).to(torch.int32)).abs())}
                            for i in order]
                    errors.append(error)
            del output,gradients,values
        create(f'rank_{rank}_result.json',{**metadata,'status':'full_attention_32768_comparison_complete',
            'cases':cases,'errors':errors,'independent_gradient_acceptance_pending':True,'elapsed_seconds':time.monotonic()-started,
            'scope':'Paired reviewed backward5 versus CPU-accumulated four-head backward7 full global attention plus outer checkpoint only. No model/FSDP/head/norms, so this does not establish whole-model capacity.'})
    except Exception:
        create(f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40),'elapsed_seconds':time.monotonic()-started})
        raise


if __name__ == '__main__':
    run()
