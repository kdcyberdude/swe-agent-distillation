"""Delayed-peer GPU dependency proof, with original frozen MLP math and caps."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from safetensors.torch import save_file

import small_sft_peer_pipeline as candidate

HERE = Path(__file__).resolve().parent
WIDTHS = (6144, 12288, 6144)
CHUNK = 64


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE']) == 6 and rank in range(6)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(rank).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group('nccl', timeout=timedelta(seconds=120))
    host = dist.new_group(backend='gloo', timeout=timedelta(seconds=120))
    private = candidate.build()
    bank = private.load(HERE/'research/small_sft_util50_bank12_binding.py', 'pipeline_probe_bank')
    # Use the real transport with small rows; bypass only the fixed 8192->12288 override.
    core = bank.original_load(HERE/'research/small_sft_util50_peer_bank.py', 'pipeline_probe_core')
    peer = core.PeerMLP(torch, dist, rank, 24)
    if rank not in (0, 2):
        dist.monitored_barrier(group=host, timeout=timedelta(seconds=120), wait_all_ranks=True)
        write(args.output/f'rank{rank}.json', dict(rank=rank, passed=True, active=False))
        dist.destroy_process_group()
        return

    generator = torch.Generator().manual_seed(913)
    weights, modules = {}, []
    config = SimpleNamespace(layer_types=['sliding_attention', 'full_attention', 'sliding_attention'])
    for layer, width in enumerate(WIDTHS):
        module = torch.nn.Module()
        module.config = config
        for name, shape, scale in (
            ('gate_proj', (width, 1536), 1536**-.5),
            ('up_proj', (width, 1536), 1536**-.5),
            ('down_proj', (1536, width), width**-.5),
        ):
            # CPU generation gives identical represented weights across GPU architectures.
            weight = (torch.randn(shape, generator=generator)*scale).bfloat16()
            weights[f'{layer}.{name}'] = weight
            projection = torch.nn.Module()
            projection.weight = torch.nn.Parameter(weight.to(rank), requires_grad=False)
            module.add_module(name, projection)
        private.schedule_layers[module] = layer
        modules.append(module)
    digest = hashlib.sha256()
    for weight in weights.values():
        digest.update(weight.view(torch.uint8).numpy().tobytes())
    weight_sha = digest.hexdigest()
    hashes = [None, None]
    dist.all_gather_object(hashes, weight_sha, group=peer.group)
    assert hashes == [weight_sha]*2
    if rank == 0:
        save_file(weights, str(args.output/'weights.safetensors'))
    del weights
    cache = private.ForwardCache(torch, budgets={6144:64*2**20, 12288:0}, first_module_only=False)
    fast = private.load(HERE/'research/small_sft_util50_bf16_lean_epilogues.py', 'pipeline_probe_math')
    fast = private._configure_math(fast, torch, cache)
    owner = torch.cuda.current_stream()
    records, retained, proof = [], [], None
    cycle = 0
    own_done = None

    def identity(module, x):
        role = 'source_head' if rank == 2 else ('peer' if x.shape[1] == 24 else 'own')
        return cycle, private.schedule_layers[module], role

    def forward(module, x):
        assert torch.cuda.current_stream() == (peer.service if identity(module, x)[2] == 'peer' else owner)
        call = cache.begin_forward(module, x, CHUNK)

        def produce(module, part):
            gate = fast.product(torch, part, module.gate_proj.weight)
            up = fast.product(torch, part, module.up_proj.weight)
            cache.save_active(gate, up)
            return fast.product(torch, fast.gate.apply(torch, gate, up), module.down_proj.weight)
        y = torch.cat([cache.produce(call, i, produce, module, part)
                       for i, part in enumerate(x.split(CHUNK, 1))], 1)
        key = identity(module, x)
        records.append(dict(key=key, x=x.detach().clone(), y=y.detach().clone()))
        return y

    def backward(module, x, incoming):
        key = identity(module, x)
        assert torch.cuda.current_stream() == (peer.service if key[2] == 'peer' else owner)
        matches = [record for record in records if record['key'] == key]
        assert len(matches) == 1
        actual = cache.vjp_parts(torch, fast, module, x, incoming, CHUNK)
        matches[0].update(incoming=incoming.detach().clone(), dx=actual.detach().clone())
        if rank == 0 and key[1:] == (0, 'own'):
            own_done.record(owner)
        return actual

    with torch.no_grad():
        for cycle in range(2):
            dist.barrier(group=peer.group)
            torch.cuda.synchronize()
            n = 123 if rank == 0 else 147
            x = torch.randn((1, n, 1536), generator=torch.Generator().manual_seed(1000+rank+cycle)).bfloat16().to(rank)
            inputs = []
            own_done = torch.cuda.Event(enable_timing=False)
            for layer, module in enumerate(modules):
                inputs.append(x)
                if rank == 2 and cycle == 1 and layer == 2:
                    # Synthetic dependency delay, excluded from any speed or MFU claim.
                    torch.cuda._sleep(500_000_000)
                x = peer.forward(module, x, forward)
            y = x
            peer_forward_done = torch.cuda.Event(enable_timing=False)
            if rank == 0:
                peer_forward_done.record(peer.service)
            incoming = torch.zeros_like(y)
            positions = [0, 50, n-1] if rank == 0 else [0, 11, n-3, n-2, n-1]
            incoming[:, positions] = 2*y[:, positions]/(1536*8)
            for module, x in reversed(list(zip(modules, inputs))):
                incoming = peer.backward(module, x, incoming, backward)
            if rank == 0 and cycle == 1:
                # This event precedes the final owner.wait_stream(service). No device sync here.
                own_done.synchronize()
                proof = dict(own_backward_complete=own_done.query(),
                             peer_forward_complete=peer_forward_done.query())
                write(args.output/'dependency-proof.json', proof)
                assert proof['own_backward_complete'] and not proof['peer_forward_complete'], proof
            torch.cuda.synchronize()
            cache.assert_drained()
            for old_y, old_dx, expected_y, expected_dx in retained:
                assert torch.equal(old_y.cpu(), expected_y) and torch.equal(old_dx.cpu(), expected_dx)
            retained.append((y, incoming, y.cpu(), incoming.cpu()))

    # References use exactly the represented BF16 weights/inputs/incoming gradients.
    metrics = private.load(HERE/'research/sft_mfu_20261013/attention_probe.py', 'pipeline_probe_metrics')
    metrics.POLICY.update(gradient_relative_L2_max=.02)
    checks, tensors = [], {}
    for index, record in enumerate(records):
        cycle_, layer, role = record['key']
        module = modules[layer]
        wg, wu, wd = [getattr(module, name).weight.float() for name in ('gate_proj','up_proj','down_proj')]
        with torch.enable_grad():
            leaf = record['x'].float().requires_grad_(True)
            expected_y = torch.nn.functional.linear(torch.nn.functional.gelu(
                torch.nn.functional.linear(leaf, wg), approximate='tanh')*torch.nn.functional.linear(leaf, wu), wd)
            expected_dx = torch.autograd.grad(expected_y, leaf, record['incoming'].float())[0]
        ys = metrics.metrics(torch, record['y'].cpu().unsqueeze(2), expected_y.detach().cpu().unsqueeze(2), 'Y')
        dxs = metrics.metrics(torch, record['dx'].cpu().unsqueeze(1), expected_dx.detach().cpu().unsqueeze(1), 'dX')
        check = dict(cycle=cycle_, layer=layer, width=WIDTHS[layer], role=role, shape=list(record['x'].shape),
                     Y=ys, dX=dxs, passed=ys['passed'] and dxs['passed'])
        checks.append(check)
        write(args.output/f'rank{rank}.checks.json', checks)
        for name in ('x','y','incoming','dx'):
            tensors[f'{index}.{name}'] = record[name].cpu()
        tensors[f'{index}.reference_Y'] = expected_y.detach().cpu()
        tensors[f'{index}.reference_dX'] = expected_dx.detach().cpu()
        assert check['passed'], check
    save_file(tensors, str(args.output/f'rank{rank}.operands.safetensors'))
    cache.assert_drained()
    transport = peer.receipt()
    assert transport['forwards'] == transport['backwards'] == 6
    state = transport['peer_pipeline']
    assert state['completed_forwards'] == state['completed_backwards'] == (2 if rank == 0 else 0)
    assert state['dense_peer_wide_calls'] == (2 if rank == 0 else 0)
    assert private.schedule_state['cache_reorders'] == (4 if rank == 0 else 0)
    assert len(checks) == (12 if rank == 0 else 6)
    reserved = torch.cuda.max_memory_reserved()
    assert reserved <= 12*2**30
    report = dict(rank=rank, active=True, passed=True, diagnostic=True, weight_sha256=weight_sha,
                  dependency_proof=proof, transport=transport, cache=cache.receipt(),
                  schedule=private.schedule_state, peak_reserved_bytes=reserved,
                  caps=metrics.POLICY, checks=len(checks),
                  scope='Small unequal natural lengths, original widths/hidden1536, all three full VJP products and same represented-input FP32 caps. Common squared-loss target weighting3+5. Synthetic delay establishes dependency overlap only; no speed, model training, useful32K or MFU claim. No external CUDA allocator used.')
    cache.release()
    write(args.output/f'rank{rank}.json', report)
    dist.monitored_barrier(group=host, timeout=timedelta(seconds=120), wait_all_ranks=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
