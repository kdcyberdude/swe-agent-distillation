"""Actual local512 VJP repeats, full-support FP64 and bounded SM120 relay screen."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import small_sft_flash_repeat as oracle
from small_sft_residual_rms_probe import UUIDS, device_uuid


def restore(torch, samples, layout, device):
    values = {}
    for row in layout:
        name = row['name']
        source = samples[name]
        if name in ('K','V'):
            source = source.expand(row['shape'])
        value = torch.empty_strided(row['shape'], row['stride'], dtype=source.dtype,
            device=device if row['device'] == 'cuda' else 'cpu')
        value.copy_(source)
        values[name] = value
    return values


def byte_equal(torch,a,b):
    return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def device_index(physical,visible):
    uuids = visible.split(',')
    if len(uuids) != len(set(uuids)) or UUIDS[physical] not in uuids:
        raise ValueError('Exact leased UUID must appear once in CUDA_VISIBLE_DEVICES')
    return uuids.index(UUIDS[physical])


def evaluate(torch, reference, gradients):
    start,stop = reference['key_range']
    rows = {}
    for name,value in zip(('dQ','dK','dV'),gradients):
        cpu = value.detach().cpu()
        selected = cpu.index_select(1,reference['indices']) if name == 'dQ' else cpu[:,start:stop]
        check = oracle.metric(torch,reference[name],selected,oracle.GRAD_LIMITS)
        check['outside_reference_support_nonzeros'] = int(cpu.count_nonzero())-int(selected.count_nonzero())
        check['passed'] &= check['outside_reference_support_nonzeros'] == 0
        rows[name] = check
    return dict(passed=all(row['passed'] for row in rows.values()),gradients=rows)


def run(torch, *, fixture, output, rank):
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = device_index(rank,os.environ['CUDA_VISIBLE_DEVICES'])
    torch.cuda.set_device(device)
    if device_uuid(torch.cuda.get_device_properties(device).uuid) != UUIDS[rank]:
        raise ValueError('Exact leased physical device required')
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(device).total_memory,device)
    if torch.are_deterministic_algorithms_enabled():
        raise ValueError('Original global determinism policy required')
    metadata = json.loads((fixture/f'rank{rank}.attention-capture.json').read_text())
    if not metadata['complete']:
        raise ValueError('Complete actual numerical capture required')
    samples = load_file(fixture/f'rank{rank}.local33.safetensors')
    for name,value in samples.items():
        digest = hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        if digest != metadata['tensors'][name]['sha256']:
            raise ValueError('Actual captured tensor changed: '+name)
    # This oracle computes all mathematical nonzero contributions and checks
    # every remaining gradient coordinate is zero; GPU calls remain full-T.
    q,k,v = [samples[name].expand_as(samples['Q']) for name in ('Q','K','V')]
    ref = oracle.reference(torch,q,k,v,samples['G'])
    if len(ref['indices']) > (436 if rank == 0 else 47):
        raise ValueError('Unexpected first-local actual gradient support')
    values = restore(torch,samples,metadata['layout'],torch.device('cuda',device))
    n = values['Q'].shape[1]
    def native():
        return torch.ops.aten._flash_attention_backward(values['G'],values['Q'],values['K'],
            values['V'],values['Y'],values['LSE'],None,None,n,n,0.,True,values['seed'],values['offset'],
            scale=1.,window_size_left=511,window_size_right=0)
    report = dict(device=rank,logical_cuda_device=device,complete=False,global_math_policy_changed=False,
        natural_tokens=n,active_reference_queries=len(ref['indices']),
        reference_key_range=ref['key_range'],limits=dict(Y=oracle.Y_LIMITS,gradient=oracle.GRAD_LIMITS),
        captured_native=evaluate(torch,ref,[samples[name] for name in ('dQ','dK','dV')]),
        native_Y=oracle.metric(torch,ref['Y'],samples['Y'].index_select(1,ref['indices']),oracle.Y_LIMITS),cases=[])
    path = output/f'rank{rank}.probe.json'
    def persist():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    persist()
    for label in ('native_before','SM120_deterministic_relay','native_after'):
        if label.startswith('SM120') and rank != 0:
            continue
        row = dict(name=label)
        report['cases'].append(row)
        try:
            if label.startswith('SM120'):
                from cudnn.sdpa.bwd import sdpa_bwd_wrapper_dsl_sm120
                from cudnn.sdpa.bwd import api_dsl
                def operation():
                    gradients = sdpa_bwd_wrapper_dsl_sm120(
                        *[values[key].transpose(1,2) for key in ('Q','K','V','Y','G')],
                        values['LSE'][:,:,:n].unsqueeze(-1),is_causal=True,
                        window_size_left=511,window_size_right=0,deterministic=True,scale_softmax=1.)
                    return tuple(gradients[key].transpose(1,2) for key in ('dq_tensor','dk_tensor','dv_tensor'))
            else:
                operation = native
            wall = time.monotonic()
            first = operation()
            torch.cuda.synchronize(device)
            row['first_call_wall_seconds'] = time.monotonic()-wall
            row['FP64'] = evaluate(torch,ref,first)
            first_cpu = tuple(value.detach().cpu() for value in first)
            second = operation()
            torch.cuda.synchronize(device)
            row['repeat_byte_exact'] = {key:byte_equal(torch,a,b.detach().cpu())
                for key,a,b in zip(('dQ','dK','dV'),first_cpu,second)}
            del first,second,first_cpu
            if label.startswith('SM120'):
                plans = list(api_dsl._wrapper_api_cache.values())
                plan = plans[-1]
                row.update(deterministic=plan.deterministic,det_2k=plan.det_2k,
                           scratch_workspace_bytes=plan.scratch_workspace_bytes())
                if plan.det_2k or not plan.deterministic or row['scratch_workspace_bytes'] > 512*2**20:
                    raise ValueError('Documented linear-memory deterministic relay required')
            times = []
            for _ in range(7):
                begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record(); actual = operation(); end.record(); end.synchronize()
                times.append(begin.elapsed_time(end)/1000)
                del actual
            row.update(seconds=times,median_seconds=statistics.median(times),complete=True)
        except Exception as error:
            # Retain unsupported/compile failures; never qualify a failed route.
            row.update(complete=False,error=repr(error))
            persist()
            if not label.startswith('SM120'):
                raise
        persist()
    stats = torch.cuda.memory_stats(device)
    report.update(complete=True,torch_reserved_peak_bytes=stats['reserved_bytes.all.peak'],
        allocator_ooms=stats['num_ooms'],allocator_retries=stats['num_alloc_retries'],
        scope='Full natural-T native and supported SM120 local512 VJPs on identical represented actual inputs. Full-support FP64; no sliced/zero-pruned GPU work, no model/MFU or training-quality qualification.')
    persist()
    if stats['num_ooms'] or stats['num_alloc_retries'] or torch.are_deterministic_algorithms_enabled():
        raise ValueError('Original math and bounded allocation contract failed')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rank',type=int,choices=(0,2),required=True)
    a = p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    import torch
    run(torch,fixture=a.fixture,output=a.output,rank=a.rank)
