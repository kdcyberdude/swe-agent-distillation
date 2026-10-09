"""Source/metadata-only applicability audit; no kernel or training dispatch."""
import ast
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOBS = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
OUTPUT = HERE/'e2b_AV_grouped_integrate_resume_20261008-reject-audit-v2.json'


def read(path):
    path = Path(path)
    assert path.stat().st_size < 8*2**20
    return json.loads(path.read_text())


def ref(path):
    path = Path(path)
    assert path.stat().st_size < 8*2**20
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def eligible(rank, record):
    return (rank in (0, 1, 5) and record['probability_shape'] == [8, 7437, 7437]
        and record['value_shape'] == [8, 7437, 512]
        and record['probability_stride'] == [7437**2, 7437, 1]
        and record['value_stride'] == [0, 512, 1] and record['dtype'] == 'torch.bfloat16')


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (128*2**20, 128*2**20))
    signal.alarm(110)
    assert list(os.sched_getaffinity(0)) == [46] and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    sources = [Path(__file__), HERE/'e2b_sft_av_cache48_v2_resume_20261008.py',
        HERE/'e2b_fused_norm_sft_resume_20261008.py', HERE/'e2b_sft_critical_path_av_cache_config_resume_20261008.py',
        ROOT/'benchmarks/training_perf/selective_checkpointing.py', ROOT/'benchmarks/training_perf/fused_softmax.py',
        ROOT/'benchmarks/training_perf/window_attention.py', HERE/'e2b_attention_bmm_alignment_resume_20261008_capture.py',
        HERE/'e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_probe_v1.py',
        HERE/'e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_kernel_v1.py']
    batch = JOBS/'e2b_attention_bmm_alignment_actual_batch_CPU_resume_20261008_v1/worker/readout-result.json'
    grouped = JOBS/'e2b_attention_bmm_alignment_actual_batch_grouped_CPU_resume_20261008_v1/worker/readout-result.json'
    assert ref(grouped)['sha256'] == 'ceab1b11665f8b17eef4d508a88498d1424174055c7c90cab1f8c7003a1356bd'
    strict, screen = read(batch), read(grouped)
    assert strict['status'] == 'ACTUAL8_HEAD_BATCH_STRICT_GATES_PASS' and strict['all16_actual_head_case_gates_pass']
    assert screen['status'] == 'ACTUAL_GROUPED8_SOURCE_AND_BYTE_AUDIT_PASS'
    av = next(c for c in screen['cases'] if c['name'] == 'forward-AV')
    assert av['exact_output_regression']['grouped_M8']['exact_BF16_bytes']
    assert av['exact_output_regression']['grouped_M8']['per_head_mismatches'] == [0]*8
    assert screen['controlled_performance'] is False and screen['full_geometry_qualification'] is False
    sources += [batch, grouped, HERE/'e2b_AV_grouped_integrate_resume_20261008_audit_v1.py',
        HERE/'e2b_AV_grouped_integrate_resume_20261008-actual-CPU-launch-receipt-v1.json',
        HERE/'e2b_AV_grouped_integrate_resume_20261008-actual-CPU-launch-v1.log']
    manifest_path = HERE/'e2b-sft-av-cache48-resume-20261008-av-manifest-v3.json'
    job = JOBS/read(manifest_path)['label']
    receipt = read(job/'receipt.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out'] and not receipt.get('resource_violation')
    sources += [manifest_path, job/'receipt.json', job/'launch.json']
    ranks, measured_calls = [], 0
    for rank in range(6):
        path = job/'worker'/f'attention-av-cache-runtime-rank{rank}.json'
        runtime = read(path); sources.append(path)
        assert runtime['completed'] and runtime['original_configure_restored']
        records = (runtime['attention_av_cache'] or {}).get('records', [])
        assert runtime['candidate_active'] is (rank in (0, 1, 5))
        assert len(records) == (1715 if runtime['candidate_active'] else 0)
        matches = [r for r in records if eligible(rank, r)]
        warmup = [r for r in matches if r['ordinal'] < 35]
        measured = [r for r in matches if r['ordinal'] >= 35]
        assert all(((r['ordinal']//35)-1) % 6 == 0 for r in measured)
        measured_calls += len(measured)
        ranks.append(dict(rank=rank, active=runtime['candidate_active'], original_save_calls=len(records),
            geometry_counts=[dict(tokens=t, width=w, calls=n) for (t,w),n in sorted(Counter((r['tokens'],r['width']) for r in records).items())],
            eligible_warmup=len(warmup), eligible_measured=len(measured), eligible_measured_ordinals=[r['ordinal'] for r in measured]))
    assert measured_calls == 56 and [r['eligible_measured'] for r in ranks] == [0,56,0,0,0,0]
    record = next(r for r in read(job/'worker/attention-av-cache-runtime-rank1.json')['attention_av_cache']['records'] if eligible(1,r))
    assert not eligible(2, record) and not eligible(5, {**record, 'probability_shape':[8,8126,8126]})
    assert not eligible(1, {**record, 'value_shape':[8,7437,256]})
    cache_tree = ast.parse(sources[3].read_text())
    selected = next(n for n in cache_tree.body if isinstance(n,ast.FunctionDef) and n.name == 'selected_av')
    scope = {}; exec(compile(ast.Module(body=[selected],type_ignores=[]),str(sources[3]),'exec'),scope)
    def scalar(shape,stride):
        return SimpleNamespace(ndim=3,shape=tuple(shape),stride=lambda:tuple(stride),dtype='BF16',device='cuda:1')
    op = object(); torch = SimpleNamespace(ops=SimpleNamespace(aten=SimpleNamespace(bmm=SimpleNamespace(default=op))),bfloat16='BF16')
    assert scope['selected_av'](op,[scalar(record['probability_shape'],record['probability_stride']),scalar(record['value_shape'],record['value_stride'])],torch)
    selected_path = HERE/'e2b-sft-av-cache48-readout-resume-20261008-result-v2.json'
    selected48 = read(selected_path); sources.append(selected_path)
    seconds = selected48['performance']['AV_cache']['seconds']
    native_ms, candidate_ms = (av['timing'][name]['median_ms'] for name in ('native_bmm','grouped_M8'))
    saved = measured_calls*(native_ms-candidate_ms)/1000
    profile_path = HERE/'e2b-sft-av-cache-profile-readout-resume-20261008-rank1-result-v1.json'
    profile = read(profile_path); sources.append(profile_path)
    costs = defaultdict(lambda:dict(calls=0,CUDA_duration_us=0))
    for group in profile['profile']['groups']:
        if group['host_operator'] == 'aten::bmm':
            row = costs[group['phase']]; row['calls'] += group['count']; row['CUDA_duration_us'] += group['CUDA_duration_us']
    assert all(name not in sys.modules for name in ('torch','triton','numpy','safetensors'))
    result = dict(status='REJECT_FIXED_GEOMETRY_FULL_SIX_INTEGRATION_COST',default_off=True,dispatch_allowed=False,
        source_sha256={r['path']:r['sha256'] for r in map(ref,sources)},checks_passed=True,actual_geometry_inventory=ranks,
        callsite=dict(path=str(ROOT/'benchmarks/training_perf/fused_softmax.py'),line=185,
            expression='output = torch.matmul(probability, value)',route='SM120 local and global attention_recompute; aten.bmm in original TorchDispatch/SAC; BF16 AV output saved once and reused during backward.'),
        qualification=dict(actual_fixture='rank1 original batch0/layer4 global AV/all8 represented heads',original_strict_reference=ref(batch),grouped_byte_audit=ref(grouped),
            reuse_only_identical_represented_fixture_and_contract=True,unseen_input_values_or_geometries_qualified=False,
            backward_or_dQ_replacement=False,rank5_geometry_replacement=False),
        optimistic_projection=dict(native_ms=native_ms,grouped_M8_ms=candidate_ms,eligible_measured_calls=measured_calls,
            projected_saving_seconds=saved,original48_loop_seconds=seconds,projected_loop_time_change_pct=-100*saved/seconds,
            original48_whole_worker_seconds=selected48['complete_worker_seconds']['av'],
            projected_whole_worker_time_change_pct=-100*saved/selected48['complete_worker_seconds']['av'],
            assumptions=['Every eligible call fully exposed','Uncontrolled operation timings transfer unchanged','Zero added dispatch/JIT/layout/synchronization cost'],
            proven_speedup_or_physical_ceiling=False),
        next_decision=dict(action='Use retained current AV profiles to isolate exposed dominant BMM/launch/reduction waits before another integration. Broader AV lengths/widths need actual represented all-head operands and original numerical gates before a useful scope can be proposed.',
            rank1_BMM_phase_costs=dict(costs),cost_scope='Kernel-duration sums can overlap; this is a source-bound ranking diagnostic, not a cross-rank critical-path or attainable speedup.',
            cheaper_CPU_cost=dict(CPU_threads=1,math_threads=1,AS_bytes=128*2**20,RSS_bytes=128*2**20,inner_seconds=110,outer_seconds=120),GPU_cost_authorized_or_needed_now=0),
        unchanged_recipe=['q/v LoRA32 alpha64','Original shifted softcapped loss/masks/global batch schedule','Selected AV48 cache and norm/softmax/native VJP/Adam precision/resources'],
        resource_receipt=dict(CPU_affinity=[46],math_threads=1,AS_RSS_cap_bytes=128*2**20,
            actual_VmHWM_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,seconds=time.monotonic()-began),
        framework_GPU_Docker_network_calls=0,fixture_array_model_payload_reads_or_hashes=0)
    assert result['resource_receipt']['actual_VmHWM_bytes'] <= 128*2**20
    with OUTPUT.open('x') as stream:json.dump(result,stream,indent=2,sort_keys=True);stream.write('\n')
    print(json.dumps(dict(status=result['status'],output=ref(OUTPUT),projection=result['optimistic_projection'],resources=result['resource_receipt'])))


if __name__ == '__main__':main()
