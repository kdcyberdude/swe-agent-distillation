"""Complete native VJPs with native/vendor primals against actual-input FP64."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--CPU-job', type=Path, required=True)
    p.add_argument('--capture-job', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    read = lambda path:json.loads(path.read_text())
    for job in (a.CPU_job, a.capture_job):
        if read(job/'receipt.json').get('exit_code') != 0 or not read(job/'worker/result.json')['passed']:
            raise ValueError('Successful CPU composition and actual fixture required')
        for name, digest in read(job/'job.json')['source_sha256'].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError('CPU/fixture source changed: '+name)
    sys.path.insert(0, str(HERE/'research'))
    from gpu_queue import UUIDS
    import pm_sft_pcie_controller_v1 as leases
    descriptors = leases.inherited_leases(leases.LAB, list(UUIDS))
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != list(UUIDS):
        raise ValueError('Original exclusive all0-5 mapping required')
    cache = a.output.parent/'cache'
    os.environ.update(CUDNN_FRONTEND_COMPILED_CACHE=str(cache/'cudnn_frontend'),
        CUDNN_FRONTEND_COMPILED_CACHE_MAX_BYTES=str(256*2**20),
        XDG_CACHE_HOME=str(cache/'xdg'), CUTE_DSL_CACHE_DIR=str(cache/'cute_dsl'))
    import torch
    from safetensors.torch import load_file
    import small_sft_gradient_layout as current
    import small_sft62_frost_attention as candidate
    from small_sft62_pair_products_probe import metrics
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    if str(prop.uuid).lower().removeprefix('gpu-') != UUIDS[0].lower().removeprefix('gpu-'):
        raise ValueError('Actual fast0 UUID required')
    torch.cuda.set_per_process_memory_fraction(12*2**30/prop.total_memory, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    folder = a.capture_job/'worker/native/capture-global34'
    meta = read(folder/'metadata.json'); fixture = folder/'operands.safetensors'
    if hashlib.sha256(fixture.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError('Actual represented input bytes changed')
    tensors = load_file(str(fixture))
    q, k, v = [tensors[name].to('cuda').transpose(1, 2).contiguous() for name in ('query', 'key', 'value')]
    g = tensors['incoming'].to('cuda')
    if q.shape != g.shape or q.shape != (1, 32140, 8, 512) or k.shape != v.shape or k.shape[2] != 1:
        raise ValueError('Actual full naturalT Q8/KV1/upstream shape required')
    k, v = k.expand_as(q), v.expand_as(q)
    providers = [current.build(torch, column_output=False, register=False),
                 candidate.build(torch, column_output=False, register=False)]
    if providers[0].source != providers[1].source or any(providers[0].proof[key] != providers[1].proof[key]
            for key in ('VJP_source_sha256', 'score_source_sha256', 'group_heads', 'pack_depth')):
        raise ValueError('The entire original native full backward must remain identical')
    report = dict(passed=False, fixture_sha256=meta['sha256'], checks=[],
        scope='Actual complete natural32140 global34 BF16 Q/K/V/incoming. Both GPU backward calls compute every original full dP/dQ/dK/dV product. FP64 oracle exploits only exactly-zero upstream rows algebraically, accounts for every causal key/value and all full-Q gradient coordinates; no skipped candidate work or useful-FLOP claim. Raw repeated-head gradients and original BF16 shared-KV reduction both checked. Forward qualification here covers all nonzero upstream query rows, alongside the prior60 sampled rows spanning the document. No performance, model or quality claim.',
        acceptance=dict(Y_relative_L2=.01, Y_peak=.10, gradient_relative_L2=.02, gradient_peak=.20,
            natural_log_LSE_max_absolute=.01, natural_log_LSE_relative_L2=.001),
        providers=[provider.proof for provider in providers])
    def save():
        (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    save(); results=[]
    for name, provider in zip(('native', 'candidate'), providers):
        y, lse = provider.forward(q, k, v)
        gradients = provider.backward(g, q, k, v, y, lse)
        torch.cuda.synchronize()
        results.append((name, y, lse, gradients))
    support = g.ne(0).any(dim=(0, 2, 3)).nonzero().flatten()
    if support.numel() != 436:
        raise ValueError('Original actual436 assistant upstream query rows required')
    positions = torch.arange(q.shape[1], device=q.device)
    kv_ref = [torch.zeros((q.shape[1], 512), dtype=torch.float64, device=q.device) for _ in range(2)]
    ref_q = torch.zeros((q.shape[1], 512), dtype=torch.float64, device=q.device)
    for head in range(8):
        qi, ki, vi, gi = [t.double() for t in (q[0, support, head], k[0, :, head], v[0, :, head], g[0, support, head])]
        scores = qi @ ki.T
        scores.masked_fill_(positions[None, :] > support[:, None], -torch.inf)
        lse_ref = torch.logsumexp(scores, dim=-1)
        probability = torch.softmax(scores, dim=-1)
        y_ref = probability @ vi
        dp = gi @ vi.T
        ds = probability*(dp-(probability*dp).sum(dim=-1, keepdim=True))
        ref_q.zero_(); ref_q[support] = ds @ ki
        ref_k, ref_v = ds.T @ qi, probability.T @ gi
        kv_ref[0].add_(ref_k); kv_ref[1].add_(ref_v)
        for name, y, lse, gradients in results:
            comparisons = dict(Y=metrics(torch, y[0, support, head], y_ref),
                dQ=metrics(torch, gradients[0][0, :, head], ref_q, True),
                dK=metrics(torch, gradients[1][0, :, head], ref_k, True),
                dV=metrics(torch, gradients[2][0, :, head], ref_v, True))
            error = lse[0, head, support].double()-lse_ref
            stats = dict(max_absolute=float(error.abs().max()),
                relative_L2=float(torch.linalg.vector_norm(error)/torch.linalg.vector_norm(lse_ref)))
            stats['passed'] = stats['max_absolute'] <= .01 and stats['relative_L2'] <= .001
            report['checks'].append(dict(mode=name, head=head, comparisons=comparisons, natural_log_LSE=stats))
            save()
            if not all(value['passed'] for value in comparisons.values()) or not stats['passed']:
                raise ValueError('Original actual-input FP64 forward/full-VJP tolerances failed')
        del qi, ki, vi, gi, scores, probability, y_ref, dp, ds, ref_k, ref_v
    for name, y, lse, gradients in results:
        checks = {key:metrics(torch, gradient.sum(dim=2)[0], ref, True)
            for key, gradient, ref in zip(('shared_dK', 'shared_dV'), gradients[1:], kv_ref)}
        report['checks'].append(dict(mode=name, shared_KV=checks)); save()
        if not all(value['passed'] for value in checks.values()):
            raise ValueError('Original shared-KV reduced gradient tolerance failed')
    stats = torch.cuda.memory_stats(0)
    if stats['num_alloc_retries'] or stats['num_ooms'] or stats['reserved_bytes.all.peak'] > 12*2**30:
        raise ValueError('Original12GiB component memory/noOOM gate failed')
    report.update(passed=True, nonzero_upstream_rows=int(support.numel()),
        allocator={key:stats[key] for key in ('reserved_bytes.all.peak', 'num_alloc_retries', 'num_ooms')})
    save()
