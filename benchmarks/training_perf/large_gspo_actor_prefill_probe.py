"""Actual native-actor operands for the bounded local prefill candidate.

The native result always feeds the next layer. Compare selected actual local
layers on both architectures, then stop before sampling/training. This is an
operation admission, not a candidate model rollout or a throughput measurement.
"""
import argparse
import inspect
import json
import os
from pathlib import Path
import shutil
import time
from types import FunctionType

import large_gspo_run as parent
import large_gspo_prefill as candidate
import large_gspo_prepared_snapshot as reuse
from large_gspo_prefill_probe import metric

ROOT = Path(os.environ.get('RL_BASELINE_REPO_ROOT', Path(__file__).resolve().parents[2]))
HERE = ROOT/'benchmarks/training_perf'
POLICY = dict(relative_l2_limit=.02, max_error_over_reference_rms_limit=.1)


def require_local_mask(torch, mask, length):
    if mask is None or mask.dtype != torch.bool or tuple(mask.shape) != (1, 1, length, length):
        raise ValueError('Actual complete canonical boolean local prefill mask required')
    columns = torch.arange(length, device=mask.device)[None, :]
    for start in range(0, length, 512):
        rows = torch.arange(start, min(start+512, length), device=mask.device)[:, None]
        expected = ((columns <= rows) & (columns > rows-1024))[None, None]
        if not torch.equal(mask[:, :, start:start+512], expected):
            raise ValueError('Actual local prefill mask differs from the canonical1024 window')


def compare_actual(torch, q, k, v, native, mask):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    length = q.shape[2]
    selected = [0, 128, 511, 512, 1023, 1024, length//2, length-1]
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        proposed = candidate.local_prefill(torch, q, k, v)
    references = []
    with sdpa_kernel([SDPBackend.MATH]):
        for head in range(0, 32, 8):
            references.append(torch.nn.functional.scaled_dot_product_attention(
                q[:, head:head+8, selected].double(),
                k[:, head//2:(head+8)//2].double().repeat_interleave(2, 1),
                v[:, head//2:(head+8)//2].double().repeat_interleave(2, 1),
                attn_mask=mask[:, :, selected], scale=1.).transpose(1, 2))
    expected = torch.cat(references, dim=2)
    checks = {name: metric(torch, value[:, selected], expected, POLICY)
              for name, value in [('native', native), ('candidate', proposed)]}
    difference = proposed.float()-native.float()
    return dict(tokens=length, selected_rows=selected, fp64=checks,
        full_native_comparison=dict(exact=bool(torch.equal(native, proposed)),
            relative_l2=float(difference.norm()/native.float().norm().clamp_min(1e-30)),
            max_absolute=float(difference.abs().max()), different_elements=int(difference.ne(0).sum())),
        passed=all(value['passed'] for value in checks.values()))


def actor_probe(torch, plan, actor, policy, prompt, generation_cache_mode,
                prepared_path, prepared_hashes, native_marlin, audit, output):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    import qat_host_cache
    import large_gspo_resident
    rank = int(os.environ['RANK'])
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    reports = audit['actual_local_prefill_checks'] = []
    mask_checked = False

    def routed(module, q, k, v, mask, **kwargs):
        nonlocal mask_checked
        result = original(module, q, k, v, mask, **kwargs)
        if rank in (0, 2) and module.layer_idx in (0, 9, 58):
            if (module.sliding_window != 1024 or q.shape[2] != 31488 or q.shape[3] != 256
                    or kwargs.get('scaling') != 1. or torch.is_grad_enabled()):
                raise ValueError('Expected actual local31488 causal actor operands')
            if not mask_checked:
                require_local_mask(torch, mask, q.shape[2])
                mask_checked = True
            report = compare_actual(torch, q, k, v, result[0], mask)
            report['layer'] = module.layer_idx
            reports.append(report)
            (output/'actual-prefill-checks.json').write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')
            if not report['passed']:
                torch.save(dict(query=q.cpu(), key=k.cpu(), value=v.cpu(), report=report),
                           output/f'failed-local-prefill-layer{module.layer_idx}.pt')
                raise ValueError('Actual native/candidate local prefill FP64 gate failed')
        return result

    generation_cache_mode(True)
    large_gspo_resident.before_generation(plan, policy, torch, audit)
    qat_host_cache.reload(torch, native_marlin, prepared_path, prepared_hashes)
    policy.eval()
    policy.config._attn_implementation = 'sdpa'
    ALL_ATTENTION_FUNCTIONS['sdpa'] = routed
    try:
        with torch.no_grad():
            ids = torch.tensor([prompt], device=0)
            torch.cuda.synchronize()
            start = time.monotonic()
            states = actor.text_model(input_ids=ids, use_cache=True)
            torch.cuda.synchronize()
            if not bool(torch.isfinite(states.last_hidden_state).all()):
                raise ValueError('Nonfinite native full-prefill hidden states')
            audit['native_full_prefill'] = dict(tokens=len(prompt), seconds=time.monotonic()-start,
                diagnostic_observer_overhead_included=True, candidate_outputs_used_by_model=False,
                hidden_shape=list(states.last_hidden_state.shape))
            del states
        if rank in (0, 2) and [r['layer'] for r in reports] != [0, 9, 58]:
            raise ValueError('Three actual native local layers required on both architectures')
    finally:
        if ALL_ATTENTION_FUNCTIONS['sdpa'] is not routed:
            raise ValueError('Actor attention binding changed during diagnostic')
        ALL_ATTENTION_FUNCTIONS['sdpa'] = original


def render_worker(source):
    source = parent.render_worker(source)
    before = '        for step in range(100000):\n'
    after = ("        from large_gspo_actor_prefill_probe import actor_probe\n"
        "        actor_probe(torch, plan, actor, policy, packed[rank % len(packed)][1], generation_cache_mode,\n"
        "            prepared_path, prepared_hashes, native_marlin, result, output)\n"
        "        result.update(passed=True, diagnostic_actor_prefill=True, performance_baseline=False,\n"
        "            candidate_model_quality_qualified=False, optimizer_updates=0)\n"
        "        return 0\n" + before)
    if source.count(before) != 1:
        raise ValueError('Exact native first-cycle boundary required')
    return source.replace(before, after, 1)


def run(plan, output):
    import qat_host_cache
    if (plan.get('actor_prefill_diagnostic') is not True or plan.get('replay_groups')
            or plan['mode'] != 'pilot'):
        raise ValueError('Fresh native-actor diagnostic plan required')
    original = qat_host_cache.snapshot
    audit = {}
    if plan.get('prepared_receipt'):
        qat_host_cache.snapshot = reuse.bind(original, json.loads(Path(plan['prepared_receipt']).read_text()), audit)
    else:
        audit['mode'] = 'Original fresh native snapshot; no retained file reuse'
    worker = FunctionType(parent.run.__code__, {**vars(parent), 'render_worker': render_worker}, 'run')
    try:
        return worker(plan, output)
    finally:
        qat_host_cache.snapshot = original
        if output.exists():
            (output/'prepared-snapshot-reuse.json').write_text(json.dumps(audit, indent=2)+'\n')


def prepare(label, operation_job, snapshot_job=None):
    import gpu_queue
    import large_gspo_prepare
    operation_job = Path(operation_job)
    snapshot_job = Path(snapshot_job) if snapshot_job is not None else None
    for job in [operation_job, *([snapshot_job] if snapshot_job else [])]:
        status = json.loads((job/'receipt.json').read_text())
        if status['exit_code'] != 0 or status['reason'] != 'completed':
            raise ValueError('Closed successful operation/index jobs required')
    operations = [json.loads((operation_job/f'worker/rank{i}.json').read_text()) for i in range(6)]
    if any(not r['passed'] or not r['closed'] for r in operations):
        raise ValueError('All-six paired synthetic operation gates required')
    manifest = json.loads((operation_job/'job.json').read_text())
    pins = {Path(path).name: digest for path, digest in manifest['source_sha256'].items()}
    if gpu_queue.sha(HERE/'large_gspo_prefill.py') != pins['large_gspo_prefill.py']:
        raise ValueError('Candidate differs from synthetic operation screen')
    receipt = snapshot_job/'worker/snapshot-receipt.json' if snapshot_job else None
    if receipt:
        proof = json.loads(receipt.read_text())
        if not proof['passed'] or not proof['closed'] or reuse.identity(proof['snapshot']) != proof['identity']:
            raise ValueError('Unchanged indexed prepared snapshot required')
    # This diagnostic returns before learning. Use the original native actor
    # initialization and its fresh paired128-token/cached-decode controls;
    # resident-learner admission is unrelated to this operation check.
    directory = large_gspo_prepare.prepare(label, attention='native_pack', reuse_mlp=True)
    source = directory/'source'
    names = [Path(__file__).name, 'large_gspo_prefill.py', 'large_gspo_prefill_probe.py',
             'large_gspo_prepared_snapshot.py']
    for name in names:
        shutil.copy2(HERE/name, source/name)
    if receipt:
        shutil.copy2(receipt, directory/'prepared-receipt.json')
    visible = ROOT/'benchmarks/results/training_perf/large_gspo_20261015'/label
    plan_path = directory/'plan.json'
    plan = json.loads(plan_path.read_text())
    plan.update(worker=Path(__file__).name, actor_prefill_diagnostic=True, worker_seconds=1200,
        prepared_receipt=str(visible/'prepared-receipt.json') if receipt else None,
        sources={str(path): gpu_queue.sha(path) for path in source.glob('*.py')})
    gpu_queue.write(plan_path, plan)
    job = json.loads((directory/'queue.json').read_text())
    paths = [*map(Path, job['source_sha256']),
             *([visible/'prepared-receipt.json'] if receipt else []),
             *[visible/'source'/name for name in names]]
    job.update(timeout_seconds=1260, source_sha256={str(p): gpu_queue.sha(p) for p in paths})
    job['decision'] = ('Actual-operand admission after all-six synthetic local-prefill gates. Native actor runs one '
        'real31488 prompt per rank and returns original native outputs at every layer. Compare local layers0/9/58 '
        'on5090rank0 and4090rank2 with unchanged2% FP64 and0.1RMS outlier gates. Original128-token/cached-decode '
        'actor byte controls remain. No sampling/optimizer/MFU/quality claim.1200s worker/1260s queue/24CPU/208GiB. '
        'The prior600s native-initialization attempt reached checkpoint materialization only near545s and '
        'closed with controller TimeoutError before actor controls; peak owned RSS180.51GiB stayed under '
        'the unchanged208GiB cap. Allow remaining paired controls, fresh snapshots and actual prefill; '
        + ('All current prepared240pairs must hash-identically to retained snapshot before symlink reuse; '
           if receipt else 'Original fresh native prepared snapshots retained, at most93GiB total; ')
        + 'original mmap reload and content checks unchanged. Failure operands at most4GiB. '
        'The native represented Q/K/V distribution cannot be qualified by synthetic inputs alone.')
    gpu_queue.validate(job)
    gpu_queue.write(directory/'queue.json', job)
    return visible/'queue.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare')
    parser.add_argument('--operation-job', type=Path)
    parser.add_argument('--snapshot-job', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(prepare(args.prepare, args.operation_job, args.snapshot_job))
    else:
        raise SystemExit(run(json.loads(args.plan.read_text()), args.output/('rank'+os.environ['RANK'])))
