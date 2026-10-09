"""Default-off head0 rounding-site diagnostic; no candidate qualification."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / 'benchmarks/gpu_setup')]
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require, sha, read, write, library, owned_sources
from e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1 import full_metric


def protected(prep, plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and plan['hold_reason'] is None and set(plan) - set(prep) == {'root_source_admission'},
            'Explicit root admission required before input reads, leases or frameworks')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Protected diagnostic field changed: ' + key)
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and all(plan['source_sha256'].get(p) == h for p, h in prep['source_sha256'].items())
            and plan['source_sha256'] == {**prep['source_sha256'], review['path']: review['sha256']},
            'Exact prepared sources plus one pinned root review required')


def run(plan_path, output):
    started = time.monotonic()
    plan = read(plan_path)
    protected(read(plan['preparation']), plan)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['UUID'] and len(os.sched_getaffinity(0)) == 1
            and not output.exists(), 'Leased GPU1, one CPU and fresh output required')
    output.mkdir()
    write(output / 'executed-plan.json', plan)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Head0 localization270s')))
    signal.setitimer(signal.ITIMER_REAL, 270)
    result = dict(completed=False, error=None, identity_joins={}, stages=[], retained_arrays=[],
                  candidate_numerical_qualification=False, training_quality_qualification=False,
                  broader_quality_qualification=False, controlled_performance=False, automatic_promotion=False,
                  new_FP64_GEMMs=0, new_FP32_GEMMs=0, new_BF16_GEMMs=0,
                  numerical_policy=plan['numerical_policy'], source_provenance=plan['earned_evidence'],
                  scope='Head0 rounding-site ablations; no shared-head sum or whole-attention qualification.')
    torch = None
    flags, previous = [], []
    try:
        for path, digest in plan['source_sha256'].items():
            require(sha(path) == digest, 'Pinned source changed: ' + path)
        prior = read(plan['earned_evidence']['full_VJP_result']['path'])
        audit = read(plan['earned_evidence']['independent_readout']['path'])
        require(prior['identity_join_pass'] and prior['completed'] and prior['precision_flags_restored']
                and prior['native_extension_restored'] and prior['first_candidate_strict_failure_head'] == 0
                and audit['status'] == 'CURRENT_JOINED_FULL_F64_VJP_STRICT_FAILURE_RETAINED'
                and prior['numerical_policy'] == audit['policy'] == plan['numerical_policy'],
                'Original same-input joined strict failure and unchanged policy required')
        for link in plan['input_files']:
            require(Path(link['path']).stat().st_size == link['bytes'] and sha(link['path']) == link['sha256'],
                    'Earned represented input/reference changed')
        from e2b_actor_density_v1 import inherited_leases, LAB, sample
        from e2b_owner_snapshot_v2 import check_owners
        leases = inherited_leases((1,))
        baseline = sample(LAB)
        base_used = baseline['gpus'][1]['memory_mib']
        require(all(o['type'] == 'G' for o in baseline['gpus'][1]['owners']), 'Foreign compute owner')

        def gate():
            current, _ = check_owners(os.getpid(), (1,), baseline, output)
            require(current['gpus'][1]['memory_mib'] - base_used <= 8192
                    and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 12 * 2**30
                    and time.monotonic() - started <= 270, '8GiB GPU/12GiB RAM/270s envelope exceeded')
            require(sum(p.stat().st_size for p in output.iterdir() if p.is_file()) <= 512 * 2**20,
                    '512MiB retained output envelope exceeded')

        import numpy as np
        import torch as torch_module
        from safetensors import safe_open
        torch = torch_module
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        require(torch.__version__ == plan['vendor_versions']['torch'] and torch.version.git_version == plan['Torch_git']
                and torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12, 0),
                'Pinned Torch and one SM120 card required')
        flags = [(torch.backends.cuda.matmul, k) for k in ('allow_tf32', 'allow_bf16_reduced_precision_reduction', 'allow_fp16_reduced_precision_reduction')]
        flags.append((torch.backends.cudnn, 'allow_tf32'))
        previous = [getattr(owner, key) for owner, key in flags]
        for owner, key in flags:
            setattr(owner, key, False)
        torch.cuda.set_per_process_memory_fraction(7 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        native = library(plan['native_library'], 'e2b_softmax_backward')
        forward = library(plan['forward_library'], 'e2b_softmax_resource_head_interleave_resume_20261008')
        n = plan['tokens']

        def tensor(role, key, shape, select=None):
            with safe_open(plan[role]['path'], framework='pt', device='cpu') as stream:
                part = stream.get_slice(key)
                require(part.get_shape() == shape, 'Original represented tensor shape differs: ' + key)
                value = part[:] if select is None else part[select]
            require(value.dtype == torch.bfloat16, 'Same represented BF16 operands required')
            return value.cuda()

        q = tensor('current_fixture', 'query', [1, 8, n, 512], (0, 0))
        k = tensor('current_fixture', 'shared_key', [n, 512])
        mask = tensor('current_fixture', 'mask', [1, 1, n, n])
        v = tensor('forward_AV', 'B', [n, 512])
        go = tensor('incoming_AV', 'gY', [8, n, 512], 0)
        retained_p = tensor('forward_AV', 'A', [8, n, n], 0)
        retained_ds = tensor('backward_dQ', 'A', [8, n, n], 0)
        retained_k = tensor('backward_dQ', 'B', [n, 512])
        result['identity_joins']['shared_K'] = torch.equal(k.view(torch.int16), retained_k.view(torch.int16))
        del retained_k
        raw_native = np.load(plan['native_scores']['path'], mmap_mode='r', allow_pickle=False)
        require(raw_native.shape == (1, 8, n, n) and raw_native.dtype == np.uint16, 'Original all8 score layout differs')
        score16 = torch.from_numpy(np.array(raw_native[0, 0], copy=True)).view(torch.bfloat16).cuda()[None, None]
        del raw_native
        p32, p16 = forward.forward(score16, mask)
        result['identity_joins']['native_P16'] = torch.equal(p16[0, 0].view(torch.int16), retained_p.view(torch.int16))
        dp16 = torch.bmm(go[None], v.T[None])[0]
        result['new_BF16_GEMMs'] += 1
        ds16 = native.backward_recompute(score16, mask, dp16[None, None])
        result['identity_joins']['native_dScore16'] = torch.equal(ds16[0, 0].view(torch.int16), retained_ds.view(torch.int16))
        require(all(result['identity_joins'].values()), 'One-head replay differs; stop before attributing rounding errors')
        result['identity_join_pass'] = True
        del score16, ds16, retained_ds, retained_p, mask
        p32, p16 = p32[0, 0], p16[0, 0].float()
        q32, k32, v32, go32 = [x.float() for x in (q, k, v, go)]
        require(all(bool(torch.isfinite(x).all()) for x in (q32, k32, v32, go32, p32, dp16)), 'Nonfinite joined operand')
        reference = {name: np.load(link['path'], mmap_mode='r', allow_pickle=False) for name, link in plan['full_references'].items()}
        require(all(x.shape == (n, 512) and x.dtype == np.float64 for x in reference.values()), 'Earned full VJP reference layout differs')

        def save(name, array):
            path = output / (name + '.npy')
            np.save(path, array, allow_pickle=False)
            result['retained_arrays'].append(dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size, role=name))
            gate()

        def assess(stage, values):
            row = dict(stage=stage, metrics={})
            for name, value in values.items():
                fp32 = value.detach().cpu().numpy()
                bits = value.to(torch.bfloat16).cpu().view(torch.uint16).numpy()
                save(stage + '-' + name + '-FP32', fp32)
                save(stage + '-' + name + '-BF16', bits)
                metric = full_metric(reference[name], bits)
                delta = fp32.astype(np.float64) - reference[name]
                metric['unrounded_FP32_relative_L2'] = float(np.linalg.norm(delta) / np.linalg.norm(reference[name]))
                metric['unrounded_FP32_max_absolute_error'] = float(np.max(np.abs(delta)))
                row['metrics'][name] = metric
            row['strict_gates_diagnostic_only'] = all(x['coordinate_and_each_row_gates_pass'] for x in row['metrics'].values())
            result['stages'].append(row)

        def mm(a, b):
            require(a.dtype == b.dtype == torch.float32 and result['new_FP32_GEMMs'] < 15, 'Declared FP32 GEMM budget exceeded')
            value = a @ b
            result['new_FP32_GEMMs'] += 1
            return value

        def gradients(probability, dp, round_ds=False):
            ds = probability * (dp - (dp * probability).sum(-1, keepdim=True))
            if round_ds:
                ds = ds.to(torch.bfloat16).float()
            return dict(gQ=mm(ds, k32), per_head_gK=mm(ds.T, q32))

        dp32 = mm(go32, v32.T)
        raw64 = np.load(plan['QK_reference']['path'], mmap_mode='r', allow_pickle=False)
        require(raw64.shape == (n, n) and raw64.dtype == np.float64, 'Earned same-input QK64 layout differs')
        score32 = torch.from_numpy(np.array(raw64, dtype=np.float32, copy=True)).cuda()
        row = torch.arange(n, device='cuda')[:, None]
        col = torch.arange(n, device='cuda')[None, :]
        score32.masked_fill_(col > row, -torch.inf)
        exact_p32 = torch.softmax(score32, -1)
        del score32, raw64, row, col
        assess('QK64_to_FP32_all_FP32', dict(Y=mm(exact_p32, v32), per_head_gV=mm(exact_p32.T, go32), **gradients(exact_p32, dp32)))
        del exact_p32
        assess('native_QK16_P32_dP32_dS32', dict(Y=mm(p32, v32), per_head_gV=mm(p32.T, go32), **gradients(p32, dp32)))
        assess('native_QK16_P16_forward', dict(Y=mm(p16, v32), per_head_gV=mm(p16.T, go32)))
        assess('native_QK16_P32_dP16_dS32', gradients(p32, dp16.float()))
        assess('native_QK16_P32_dP16_dS16', gradients(p32, dp16.float(), round_ds=True))
        require(result['new_FP32_GEMMs'] == 15 and result['new_BF16_GEMMs'] == 1, 'Declared fixed ablation coverage differs')
        result['direct_BF16_floor'] = {}
        result['retained_native_metrics'] = {}
        for name, ref in reference.items():
            floor_bits = torch.from_numpy(np.array(ref, copy=True)).to(torch.bfloat16).view(torch.uint16).numpy()
            save('direct-FP64-floor-' + name + '-BF16', floor_bits)
            result['direct_BF16_floor'][name] = full_metric(ref, floor_bits)
            link = plan['native_outputs'][name]
            bits = np.load(link['path'], mmap_mode='r', allow_pickle=False)
            require(bits.shape == (8, n, 512) and bits.dtype == np.uint16, 'Earned all8 native output layout differs')
            result['retained_native_metrics'][name] = full_metric(ref, bits[0])
            require(result['retained_native_metrics'][name] == prior['cases'][0]['metrics'][name]['native'], 'Retained native metric differs')
        result.update(completed=True, status='HEAD0_ROUNDING_SITE_DIAGNOSTIC_COMPLETE_INDEPENDENT_READER_REQUIRED',
                      inherited_leases=list(leases), actual_owned_sources=owned_sources(plan),
                      precision_path_scope='Native library P32; only first ablation uses Torch softmax. No claim of exact native unrounded Jacobian order.',
                      interpretation='Changes are nonadditive accuracy diagnostics. No hardware limit, whole-training speed or candidate promotion follows.')
        gate()
    except BaseException as error:
        result['error'] = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        for (owner, key), value in zip(flags, previous):
            setattr(owner, key, value)
        signal.setitimer(signal.ITIMER_REAL, 0)
        result.update(worker_sha256=sha(__file__), plan_sha256=sha(plan_path), worker_seconds=time.monotonic() - started,
                      CPU_affinity=sorted(os.sched_getaffinity(0)), peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved() if torch else 0,
                      precision_flags_restored=all(getattr(owner, key) == value for (owner, key), value in zip(flags, previous)),
                      physical_GPU=1, UUID=plan['UUID'], original_optimizer_updates=0)
        write(output / 'head0-precision-localization-result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"GPU_framework_calls":0}')
    else:
        require(args.plan and args.output, 'Admitted plan and fresh output required')
        run(args.plan, args.output)
