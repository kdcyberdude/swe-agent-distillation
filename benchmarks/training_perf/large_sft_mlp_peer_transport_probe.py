"""Six-rank native whole-MLP work sharing: rows, VJPs, lifetime and timing.

Normalized attention inputs and captured down-projection incoming rows are
explicit proxies. This screen admits no full-model accuracy or MFU claim.
"""
import argparse
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
import time

try:
    from . import large_sft_mlp_peer_probe as parent
    from . import large_sft_mlp_peer as peer
except ImportError:
    import large_sft_mlp_peer_probe as parent
    import large_sft_mlp_peer as peer

base = parent.base
PAIRS = ((2,0),(3,1),(4,5))


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    sys.path[:0] = [str(base.ROOT/'grpo_workstation_lab/adapters'),str(base.HERE)]
    import torch
    import torch.distributed as dist
    from safetensors import safe_open
    from safetensors.torch import load_file
    import qat_actor_native_marlin_linear_v4 as native
    import large_sft_rmsnorm_oracle as metrics
    rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device('cuda',rank)
    props = torch.cuda.get_device_properties(device)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[rank].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(12*2**30/props.total_memory,device)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    native.disable_native_marlin_cpu_mirror()
    dist.init_process_group('gloo',timeout=timedelta(seconds=240))
    groups = {}
    for members in PAIRS:groups[members] = dist.new_group(list(members),backend='nccl',timeout=timedelta(seconds=240))
    pair = next(p for p in PAIRS if rank in p)
    other = pair[1] if rank == pair[0] else pair[0]
    tokens = plan['actual_tokens'][rank]
    state = peer.build(torch)(rank=rank,peer=other,sender=rank == pair[0],group=groups[pair],
        tokens=tokens,peer_tokens=plan['actual_tokens'][other])
    decode = base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','peer_transport_decode')
    reuse = base.load(base.RESEARCH/
        'sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py','peer_transport_reuse')
    stems = {kind:f'model.language_model.layers.58.mlp.{kind}_proj' for kind in ('gate','up','down')}
    weights,specs = {},{}
    for kind,stem in stems.items():
        with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
            packed = reader.get_tensor(stem+'.weight_packed').to(device)
            scales = reader.get_tensor(stem+'.weight_scale').to(device)
        weights[kind] = decode.decode_weight(packed,scales)
        specs[kind] = native.make_native_marlin_spec(native.BASE,stem,tuple(weights[kind].shape))
        del packed,scales
    grouped = tuple(stems[k] for k in ('gate','up'))
    for kind,bounds in (('gate',(0,21504)),('up',(21504,43008))):
        specs[kind].update(group_stems=grouped,group_shape=(43008,5376),output_slice=bounds)
    assert base.sha(plan['capture']['path']) == plan['capture']['sha256']
    x = load_file(plan['capture']['path'])['inputs'][:,:tokens].to(device).contiguous()
    assert tuple(x.shape) == (1,tokens,5376)
    incoming_record = base.read(plan['incoming_captures']['58'])
    assert base.sha(incoming_record['path']) == incoming_record['sha256']
    captured = load_file(incoming_record['path'])['incoming']
    go = captured.repeat((tokens+len(captured)-1)//len(captured),1)[:tokens].unsqueeze(0).to(device).contiguous()
    del captured
    checks = []
    audit = False
    def check(name,actual,reference):
        row = metrics.metric(torch,actual,reference)
        row['name'] = name
        checks.append(row)
        assert row['finite'] and row['relative_L2'] <= .005
        assert row['max_representation_excess_over_RMS'] <= .02 and row['significant_outlier_count'] == 0,row
    def original(value):
        do_audit = audit and value.shape[1] == peer.ROWS and torch.is_grad_enabled()
        pieces = []
        for part in value.split(1024,dim=1):
            begin(dict(path=specs['gate']['path'],stems=list(grouped)),part)
            gate = native.NativeMarlinFixedBase.apply(part,weights['gate'],specs['gate'])
            activated = torch.nn.functional.gelu(gate,approximate='tanh')
            up = native.NativeMarlinFixedBase.apply(part,weights['up'],specs['up'])
            hidden = activated*up
            end()
            y = native.NativeMarlinFixedBase.apply(hidden,weights['down'],specs['down'])
            if do_audit:
                with torch.no_grad():
                    for kind,actual,operand in (('gate',gate,part),('up',up,part),('down',y,hidden)):
                        check('forward_'+kind,actual,operand.double()@weights[kind].double().T)
                def hook(kind):
                    def capture(incoming):
                        with torch.no_grad():
                            check('VJP_'+kind,incoming@weights[kind],incoming.double()@weights[kind].double())
                    return capture
                gate.register_hook(hook('gate'))
                up.register_hook(hook('up'))
                y.register_hook(hook('down'))
            pieces.append(y)
        return torch.cat(pieces,dim=1)
    def stage(shared):
        with torch.no_grad():first = state.forward(x,original,recompute=False) if shared else original(x)
        inputs = x.detach().requires_grad_()
        replay = state.forward(inputs,original,recompute=True) if shared else original(inputs)
        gx, = torch.autograd.grad(replay,inputs,go)
        return first.detach(),replay.detach(),gx.detach()
    output.mkdir(parents=True,exist_ok=True)
    began = time.monotonic()
    try:
        with reuse.sibling_output_reuse(native,True) as (reuse_stats,begin,end):
            control = tuple(v.cpu() for v in stage(False))
            audit = True
            candidate = stage(True)
            audit = False
            differences = []
            for name,actual,reference in zip(('first_Y','replay_Y','gX'),candidate,control):
                actual = actual.cpu()
                difference = actual.double()-reference.double()
                relative = float(difference.norm()/reference.double().norm().clamp_min(1e-30))
                row = dict(name=name,finite=bool(torch.isfinite(actual).all()),relative_L2_drift=relative,
                    unequal_BF16_elements=int((actual.view(torch.int16)!=reference.view(torch.int16)).sum()),
                    elements=actual.numel())
                differences.append(row)
                assert row['finite'] and relative <= .005,row
            del candidate,control,difference,actual,reference
            trials = []
            for shared in (False,True):
                seconds = []
                for _ in range(5):
                    dist.barrier()
                    torch.cuda.synchronize(device)
                    started = time.monotonic()
                    values = stage(shared)
                    torch.cuda.synchronize(device)
                    seconds.append(time.monotonic()-started)
                    del values
                trials.append(dict(shared=shared,seconds=seconds))
        state.close()
        assert len(checks) == (0 if state.sender else 36)
        assert not state.active and not state.retired
        report = dict(rank=rank,runtime_uuid=str(props.uuid),complete=True,passed=True,
            source_sha256=plan['source_sha256'],actual_MLP_input=False,actual_tokens=tokens,
            comparisons=differences,remote_primitive_FP64_checks=checks,trials=trials,
            state=state.stats,reuse=reuse_stats,seconds=time.monotonic()-began,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(device),
            MFU_qualified=False,training_quality_qualified=False)
        base.write(output/f'rank{rank}.result.json',report)
        dist.barrier()
        if rank == 0:
            rows = [base.read(output/f'rank{r}.result.json') for r in range(6)]
            control = [max(r['trials'][0]['seconds'][i] for r in rows) for i in range(5)]
            candidate = [max(r['trials'][1]['seconds'][i] for r in rows) for i in range(5)]
            base.write(output/'result.json',dict(schema='large_sft_MLP_peer_transport_screen_v1',
                ranks=rows,complete=True,passed=all(r['passed'] for r in rows),
                source_sha256=plan['source_sha256'],control_seconds=control,candidate_seconds=candidate,
                mean_speedup=sum(control)/sum(candidate),actual_MLP_input=False,
                MFU_qualified=False,training_quality_qualified=False,scope=__doc__))
        dist.barrier(group=groups[pair])
        dist.destroy_process_group(groups[pair])
        dist.destroy_process_group()
    except BaseException as error:
        base.write(output/f'rank{rank}.failure.json',dict(rank=rank,error=repr(error),
            state=state.stats,checks=checks,passed=False))
        peer.FAILED_STATES.append(state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true')
    args = parser.parse_args()
    if args.rank:run(base.read(args.plan),args.output)
    else:
        for path,digest in base.read(args.plan)['source_sha256'].items():assert base.sha(path) == digest
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',
            '--nnodes=1','--nproc-per-node=6',__file__,'--rank','--plan',str(args.plan),
            '--output',str(args.output)],check=True,timeout=300)
