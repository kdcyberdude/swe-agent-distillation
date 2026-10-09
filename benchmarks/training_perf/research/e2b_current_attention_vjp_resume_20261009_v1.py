"""Default-off current-input full attention VJP, gated by retained native joins."""
import argparse
import ast
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / 'benchmarks/gpu_setup')]
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require, sha, read, write, library, owned_sources
from e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1 import attention_source, full_metric


def protected(prep, plan):
    require(prep['default_off'] and not prep['dispatch_allowed'] and not plan['default_off']
            and plan['dispatch_allowed'] and plan['hold_reason'] is None
            and set(plan) - set(prep) == {'root_source_admission'}, 'Explicit root admission required')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Protected current VJP field changed: ' + key)
    require(all(plan['source_sha256'].get(p) == h for p, h in prep['source_sha256'].items()), 'Source closure changed')
    link = plan['root_source_admission']
    require(set(link) == {'path', 'sha256'} and plan['source_sha256'].get(link['path']) == link['sha256'], 'Pinned root review required')


def run(plan_path, output):
    start = time.monotonic()
    plan = read(plan_path)
    protected(read(plan['preparation']), plan)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['UUID'] and len(os.sched_getaffinity(0)) == 1
            and not output.exists(), 'Leased G1, one CPU and fresh output required')
    output.mkdir()
    write(output / 'executed-plan.json', plan)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Current attention VJP270s')))
    signal.setitimer(signal.ITIMER_REAL, 270)
    result = dict(completed=False, error=None, identity_join_pass=False, current_full_attention_VJP_qualified=False,
                  training_quality_qualified=False, controlled_performance=False, automatic_promotion=False,
                  numerical_policy=plan['numerical_policy'], cases=[], retained_arrays=[], shared_reduction={})
    torch = None
    flags, previous = [], []
    captures, outputs, retained = {}, {}, result['retained_arrays']
    old_extension = None
    try:
        for path, digest in plan['source_sha256'].items():
            require(sha(path) == digest, 'Pinned source changed: ' + path)
        audit = read(plan['current_all8_audit']['path'])
        old = read(plan['retained_AV_dQ_audit']['path'])
        require(audit['status'] == 'ACTUAL_CURRENT_ALL8_QK_SOURCE_AND_F64_PASS'
                and audit['all8_candidate_arithmetic_qualified'] is True
                and old['capture_verified'] and old['incoming_QK_is_native_dQ_A']
                and old['represented_heads'] == list(range(8)), 'Earned current QK and actual all-head incoming capture required')
        for link in [plan['current_fixture'], *plan['retained_payloads'].values(), *plan['QK_references'], *plan['QK_outputs']]:
            require(Path(link['path']).stat().st_size == link['bytes'] and sha(link['path']) == link['sha256'], 'Represented payload/reference changed')
        from e2b_actor_density_v1 import inherited_leases, LAB, sample
        from e2b_owner_snapshot_v2 import check_owners
        leases = inherited_leases((1,))
        baseline = sample(LAB)
        base_used = baseline['gpus'][1]['memory_mib']
        require(all(o['type'] == 'G' for o in baseline['gpus'][1]['owners']), 'Foreign compute owner before current VJP')

        def gate():
            current, _ = check_owners(os.getpid(), (1,), baseline, output)
            require(current['gpus'][1]['memory_mib'] - base_used <= 12288
                    and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 16 * 2**30
                    and time.monotonic() - start <= 270, '12GiB GPU, 16GiB host or270s envelope exceeded')
            require(sum(p.stat().st_size for p in output.iterdir() if p.is_file()) <= 3 * 2**30, 'Retained3GiB envelope exceeded')

        import numpy as np
        import torch as torch_module
        torch = torch_module
        from safetensors.torch import load_file
        import fused_softmax
        import softmax_backward
        from e2b_global_triangular_qk_kernel_resume_20261008_v1 import triangular_qk
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        require(torch.__version__ == plan['vendor_versions']['torch'] and torch.version.git_version == plan['Torch_git']
                and torch.cuda.get_device_capability(0) == (12, 0) and torch.cuda.device_count() == 1, 'Pinned Torch and G1 SM120 required')
        flags = [(torch.backends.cuda.matmul, k) for k in ('allow_tf32', 'allow_bf16_reduced_precision_reduction', 'allow_fp16_reduced_precision_reduction')]
        flags.append((torch.backends.cudnn, 'allow_tf32'))
        previous = [getattr(owner, key) for owner, key in flags]
        for owner, key in flags:
            setattr(owner, key, False)
        torch.cuda.set_per_process_memory_fraction(11 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        native = library(plan['native_library'], 'e2b_softmax_backward')
        forward = library(plan['forward_library'], 'e2b_softmax_resource_head_interleave_resume_20261008')
        class Proxy:
            forward_recompute = staticmethod(forward.forward_recompute)
            backward_recompute = staticmethod(native.backward_recompute)
        old_extension = softmax_backward.extension
        softmax_backward.extension = lambda: Proxy
        data = load_file(plan['current_fixture']['path'], device='cpu')
        av = load_file(plan['retained_payloads']['forward_AV']['path'], device='cpu')
        dq = load_file(plan['retained_payloads']['backward_dQ']['path'], device='cpu')
        incoming = load_file(plan['retained_payloads']['incoming_AV']['path'], device='cpu')['gY']
        n = plan['tokens']
        require(torch.equal(data['shared_key'].view(torch.int16), dq['B'].view(torch.int16)), 'Current shared-K and retained dQ B identity failed')
        q = torch.empty_strided((1, 8, n, 512), tuple(plan['query_stride']), dtype=torch.bfloat16, device='cuda')
        q.copy_(data['query'])
        q.requires_grad_(True)
        k = data['shared_key'].cuda().reshape(1, 1, n, 512).requires_grad_(True)
        v = av['B'].cuda().reshape(1, 1, n, 512).requires_grad_(True)
        mask = data['mask'].cuda()
        go = incoming.cuda().transpose(0, 1).unsqueeze(0).contiguous()
        require(list(q.stride()) == plan['query_stride'] and list(incoming.shape) == [8, n, 512]
                and all(bool(torch.isfinite(x).all()) for x in (q, k, v, go)), 'Actual same represented inputs required')
        del data
        handles = {}
        class NativeBackwardQK(torch.autograd.Function):
            @staticmethod
            def forward(ctx, query, key):
                ctx.save_for_backward(query, key)
                value = torch.empty((1, 8, n, n), dtype=torch.bfloat16, device='cuda')
                handles['current'] = triangular_qk[((n + 63) // 64, (n + 63) // 64, 8)](
                    query[0], key[0, 0], value[0], n, *query[0].stride(), *key[0, 0].stride(),
                    num_warps=4, num_stages=2, enable_fp_fusion=False)
                return value
            @staticmethod
            def backward(ctx, gradient):
                query, key = ctx.saved_tensors
                require(gradient.dtype == torch.bfloat16 and list(gradient.shape) == [1, 8, n, n], 'Original represented native dScore required')
                gq = torch.bmm(gradient.reshape(8, n, n), key.reshape(8, n, 512)).reshape(query.shape)
                gkt = torch.bmm(query.reshape(8, n, 512).transpose(1, 2), gradient.reshape(8, n, n))
                return gq, gkt.transpose(1, 2).reshape(key.shape)

        def helper(arm):
            def scores(query, key):
                value = torch.matmul(query, key.transpose(2, 3)) if arm == 'native' else NativeBackwardQK.apply(query, key)
                captures[arm + '.scores'] = value.detach()
                value.register_hook(lambda gradient: captures.__setitem__(arm + '.dScore', gradient.detach()))
                return value
            return scores

        def save(name, value):
            path = output / (name + '.npy')
            np.save(path, value, allow_pickle=False)
            link = dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path), role=name)
            retained.append(link)
            gate()
            return link

        def exact_chunks(device, host):
            require(list(device.shape) == list(host.shape), 'Exact identity shape differs')
            for head in range(8):
                for row in range(0, n, 128):
                    if not torch.equal(device[head, row:row + 128].cpu().view(torch.int16), host[head, row:row + 128].view(torch.int16)):
                        mismatch = dict(head=head, row_start=row, rows=min(128, n - row))
                        save('first-identity-device', device[head, row:row + 128].cpu().view(torch.uint16).numpy())
                        save('first-identity-retained', host[head, row:row + 128].view(torch.uint16).numpy())
                        result['first_identity_mismatch'] = mismatch
                        return False
            return True

        source = attention_source()[1]
        for arm in ('native', 'candidate'):
            scope = {**vars(fused_softmax), '_scores': helper(arm)}
            exec(compile(source, str(HERE.parent / 'fused_softmax.py') + ':raw-QK-only', 'exec'), scope)
            y, p = scope['attention'](types.SimpleNamespace(num_key_value_groups=8), q, k, v, mask, scaling=1., recompute=True)
            gq, gk, gv = torch.autograd.grad(y, (q, k, v), grad_outputs=go)
            captures[arm + '.P'] = p.detach()
            outputs[arm] = dict(Y=y.detach().transpose(1, 2)[0].cpu(), gQ=gq.detach()[0].cpu(),
                                gK=gk.detach()[0, 0].cpu(), gV=gv.detach()[0, 0].cpu())
            if arm == 'native':
                joins = dict(shared_K=True, native_probability=exact_chunks(p[0], av['A']),
                             native_AV_output=exact_chunks(outputs[arm]['Y'].cuda(), av['Y']),
                             native_dScore=exact_chunks(captures[arm + '.dScore'][0], dq['A']),
                             native_dQ=exact_chunks(outputs[arm]['gQ'].cuda(), dq['Y']))
                result['identity_joins'] = joins
                require(all(joins.values()), 'Retained native P/AV/dScore/dQ identity failed; minimal current capture required')
                result['identity_join_pass'] = True
            old_scores = np.load(next(x['path'] for x in plan['QK_outputs'] if x['role'] == arm), mmap_mode='r', allow_pickle=False)
            score_bits = captures[arm + '.scores'][0].cpu().view(torch.uint16).numpy()
            require(np.array_equal(score_bits, old_scores[0]), 'Same-source current all8 represented QK replay differs')
            del score_bits, old_scores
            ds = captures[arm + '.dScore'].reshape(8, n, n)
            per_k = torch.bmm(q.reshape(8, n, 512).transpose(1, 2), ds).transpose(1, 2)
            av_gradient = go.transpose(1, 2).reshape(8, n, 512)
            per_v = torch.bmm(p.reshape(8, n, n).transpose(1, 2), av_gradient)
            reduction = dict(gK_sum_bytes_exact=torch.equal(per_k.sum(0).cpu().view(torch.int16), outputs[arm]['gK'].view(torch.int16)),
                             gV_sum_bytes_exact=torch.equal(per_v.sum(0).cpu().view(torch.int16), outputs[arm]['gV'].view(torch.int16)),
                             policy='Original per-head BF16 BMM followed by original repeat_kv shared-head sum; F64 unrounded shared sum is a separate reference.')
            require(reduction['gK_sum_bytes_exact'] and reduction['gV_sum_bytes_exact'], 'Original shared-head reduction order identity differs')
            result['shared_reduction'][arm] = reduction
            outputs[arm].update(per_head_gK=per_k.detach().cpu(), per_head_gV=per_v.detach().cpu())
            for name, value in outputs[arm].items():
                require(value.dtype == torch.bfloat16 and bool(torch.isfinite(value).all()), 'Native/candidate full frame output nonfinite')
                save(arm + '-' + name + '-BF16', value.view(torch.uint16).numpy())
            del y, p, gq, gk, gv, per_k, per_v
            gate()
        del av, dq, incoming
        result['full_incoming_dScore_bytes_equal_diagnostic'] = torch.equal(captures['native.dScore'].view(torch.int16), captures['candidate.dScore'].view(torch.int16))
        differences = []
        first = True
        for head in range(8):
            a, b = [captures[arm + '.dScore'][0, head] for arm in ('native', 'candidate')]
            count = int((a.view(torch.int16) != b.view(torch.int16)).sum().item())
            differences.append(dict(head=head, differing_BF16_coordinates=count))
            if count and first:
                save('first-incoming-native-head' + str(head), a.cpu().view(torch.uint16).numpy())
                save('first-incoming-candidate-head' + str(head), b.cpu().view(torch.uint16).numpy())
                first = False
        result['incoming_dScore_differences'] = differences
        del captures
        captures = {}
        shared = {name: torch.zeros((n, 512), dtype=torch.float64, device='cuda') for name in ('gK', 'gV')}
        for head, link in enumerate(plan['QK_references']):
            require(link['head'] == head, 'Original same-input F64 QK head order differs')
            raw = np.load(link['path'], mmap_mode='r', allow_pickle=False)
            score = torch.from_numpy(np.array(raw, copy=True)).cuda()
            row = torch.arange(n, device='cuda')[:, None]
            col = torch.arange(n, device='cuda')[None, :]
            score.masked_fill_(col > row, -torch.inf)
            probability = torch.softmax(score, -1)
            del score, raw, row, col
            q64, k64, v64 = q[0, head].double(), k[0, 0].double(), v[0, 0].double()
            incoming64 = go[0, :, head].double()
            y64 = probability @ v64
            dp64 = incoming64 @ v64.T
            ds64 = probability * (dp64 - (dp64 * probability).sum(-1, keepdim=True))
            reference = dict(Y=y64, gQ=ds64 @ k64, per_head_gK=ds64.T @ q64, per_head_gV=probability.T @ incoming64)
            shared['gK'] += reference['per_head_gK']
            shared['gV'] += reference['per_head_gV']
            case = dict(head=head, QK_reference_reused=link, full_F64_reference_contract='Same represented BF16 Q/sharedK/sharedV/incomingAV; F64 causal QK/softmax/AV and full mathematical VJP, no intermediate BF16 rounding.', metrics={})
            for name, value in reference.items():
                array = value.detach().cpu().numpy()
                reference_link = save('head' + str(head) + '-' + name + '-reference64', array)
                case['metrics'][name] = dict(reference=reference_link, **{arm: full_metric(array, outputs[arm][name][head].view(torch.uint16).numpy()) for arm in ('native', 'candidate')})
            result['cases'].append(case)
            del probability, q64, k64, v64, incoming64, y64, dp64, ds64, reference, value, array
            gate()
            if not all(m['candidate']['coordinate_and_each_row_gates_pass'] for m in case['metrics'].values()):
                result['first_candidate_strict_failure_head'] = head
                break
        if len(result['cases']) == 8 and all(m['candidate']['coordinate_and_each_row_gates_pass'] for c in result['cases'] for m in c['metrics'].values()):
            result['shared_F64_metrics'] = {}
            for name, value in shared.items():
                array = value.cpu().numpy()
                reference_link = save('shared-' + name + '-reference64', array)
                result['shared_F64_metrics'][name] = dict(reference=reference_link, **{arm: full_metric(array, outputs[arm][name].view(torch.uint16).numpy()) for arm in ('native', 'candidate')})
        handle = handles['current']
        result['compiled_kernel'] = dict(n_regs=handle.n_regs, n_spills=handle.n_spills, shared=handle.metadata.shared, artifacts={})
        for kind, blob in (('ptx', handle.asm['ptx'].encode()), ('cubin', handle.asm['cubin'])):
            path = output / ('current-full-VJP.' + kind)
            path.write_bytes(blob)
            result['compiled_kernel']['artifacts'][kind] = dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))
        candidate_pass = len(result['cases']) == 8 and 'shared_F64_metrics' in result and all(
            m['candidate']['coordinate_and_each_row_gates_pass'] for m in result['shared_F64_metrics'].values())
        result.update(completed=True, candidate_full_F64_gates_pass=candidate_pass,
                      numerical_status='CURRENT_JOINED_FULL_F64_VJP_SCREEN_PASS_INDEPENDENT_READER_REQUIRED' if candidate_pass else 'FIRST_CURRENT_FULL_F64_VJP_STRICT_FAILURE_RETAINED',
                      new_F64_QK_GEMMs=0, reused_F64_QK_heads=[c['head'] for c in result['cases']],
                      actual_owned_sources=owned_sources(plan), inherited_leases=list(leases),
                      timing_scope='No timing screen: source joins and numerical qualification only; diagnostic may overlap disjoint jobs.')
        gate()
    except BaseException as error:
        result['error'] = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        if old_extension is not None:
            softmax_backward.extension = old_extension
        for (owner, key), value in zip(flags, previous):
            setattr(owner, key, value)
        signal.setitimer(signal.ITIMER_REAL, 0)
        result.update(worker_sha256=sha(__file__), plan_sha256=sha(plan_path), worker_seconds=time.monotonic() - start,
                      CPU_affinity=sorted(os.sched_getaffinity(0)), peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved() if torch else 0,
                      precision_flags_restored=all(getattr(owner, key) == value for (owner, key), value in zip(flags, previous)),
                      native_extension_restored=old_extension is not None and softmax_backward.extension is old_extension,
                      current_query_and_shared_K_provenance=True, reused_actual_incoming_AV_provenance_earned=result['identity_join_pass'],
                      original_optimizer_updates=0, physical_GPU=1, UUID=plan['UUID'])
        write(output / 'current-full-VJP-result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"GPU_framework_calls":0}')
    else:
        require(args.plan and args.output, 'Actual root plan and fresh output required')
        run(args.plan, args.output)
