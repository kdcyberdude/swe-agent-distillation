"""Bounded stdlib audit of admitted six-rank wall phases and retained profiles."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import statistics
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PHASES = ('forward_seconds', 'backward_seconds', 'gradient_validation_clip_seconds',
    'optimizer_seconds', 'final_sync_wait_seconds')


def main():
    began = time.monotonic()
    assert len(os.sched_getaffinity(0)) <= 2 and os.environ.get('CUDA_VISIBLE_DEVICES', '') == ''
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    pins = {}; bytes_read = 0
    def read(path):
        nonlocal bytes_read
        path = Path(path).resolve(); payload = path.read_bytes(); bytes_read += len(payload)
        pins[str(path)] = hashlib.sha256(payload).hexdigest()
        return json.loads(payload)
    def pin(path):
        path = Path(path).resolve()
        with path.open('rb') as stream:
            pins[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
    admission = read(HERE/'e2b-softmax-resource-sft-readout-resume-20261008-result-v1.json')
    assert admission['status'] == 'EXACT_REFERENCE_CONTROL_CANDIDATE_TRAJECTORY_AND_FULL_STATES_VERIFIED'
    assert admission['all42_loss_full100_gradient_hash_rows_exact'] is True
    assert admission['all100_adapter_and_all6rank400Adam_and100UPDATE1gradient_payloads_bytes_exact'] is True
    for path, digest in admission['evidence_sha256'].items():
        pin(path); assert pins[path] == digest
    arms = {}; raw = {}
    for arm in ('native', 'forward_interleave'):
        job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/('e2b_softmax_forward_schedule_sft_resume_20261008_'+arm+'_v2')
        manifest, launch, receipt, result = [read(job/n) for n in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json')]
        assert manifest['kind'] == 'performance' and manifest['diagnostic_timing'] is False
        assert manifest['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6))
        assert launch['job_sha256'] == pins[str(job/'job.json')] and manifest['source_sha256'] == launch['source_sha256']
        assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
        assert 0 < receipt['wall_seconds'] <= 90 and not receipt.get('resource_violation')
        assert result['world_size'] == 6 and result['diagnostic_timing'] is False and result['profiled_repetition'] is None
        assert result['measured_loop'] == admission['performance'][arm]
        raw[arm] = result
        ranks = []
        for item in result['per_rank']:
            rank = item['rank']; rows = item['rows'][1:]
            assert len(rows) == 6 and [x['repetition'] for x in rows] == list(range(1, 7))
            assert all(not x['warmup'] and not x['profiled'] for x in rows)
            phase = {name: math.fsum(x[name] for x in rows) for name in PHASES}
            rank_steps = math.fsum(x['step_seconds'] for x in rows)
            assert abs(rank_steps - math.fsum(phase.values())) < 1e-9
            rank_loop = item['measured_loop_energy']['seconds']
            ranks.append({'rank': rank, 'physical_GPU': rank, 'architecture': 'SM120' if rank in (0, 1, 5) else 'SM89',
                'UUID': result['uuids'][rank], 'input_tokens': [x['input_tokens'] for x in rows],
                'phase_seconds_sum': phase, 'rank_step_sum_seconds': rank_steps,
                'phase_fraction_of_rank_step_sum': {k: v/rank_steps for k,v in phase.items()},
                'rank_measured_covering_loop_seconds': rank_loop,
                'covering_loop_minus_step_sum_seconds': rank_loop-rank_steps,
                'peak_allocated_GiB': max(x['peak_allocated_bytes'] for x in rows)/2**30,
                'peak_reserved_GiB': max(x['peak_reserved_bytes'] for x in rows)/2**30,
                'measured_cache_saved_calls': [x['checkpoint_cache_observation']['saved_calls'] for x in rows],
                'measured_cache_reused_calls': [x['checkpoint_cache_observation']['reused_calls'] for x in rows],
                'phase_rows': [{k: x[k] for k in ('repetition', 'input_tokens', *PHASES, 'step_seconds', 'started_utc', 'ended_utc')} for x in rows]})
            read(job/'worker'/('softmax-forward-runtime-rank'+str(rank)+'.json'))
        per_update = []
        for index in range(6):
            rows = [r['rows'][index+1] for r in result['per_rank']]
            forward = [x['forward_seconds'] for x in rows]; backward = [x['backward_seconds'] for x in rows]
            combined = [a+b for a,b in zip(forward, backward)]
            center_f = statistics.mean(forward); center_b = statistics.mean(backward)
            covariance = math.fsum((a-center_f)*(b-center_b) for a,b in zip(forward, backward))
            denominator = math.sqrt(math.fsum((a-center_f)**2 for a in forward)*math.fsum((b-center_b)**2 for b in backward))
            per_update.append({'update': index+1, 'longest_forward_rank': max(range(6), key=forward.__getitem__),
                'longest_forward_seconds': max(forward), 'shortest_forward_seconds': min(forward),
                'forward_rank_range_seconds': max(forward)-min(forward),
                'forward_plus_backward_rank_range_seconds': max(combined)-min(combined),
                'forward_plus_backward_max_seconds': max(combined),
                'forward_backward_rank_Pearson_correlation': covariance/denominator if denominator else None,
                'largest_final_barrier_seconds': max(x['final_sync_wait_seconds'] for x in rows),
                'largest_step_rank': max(range(6), key=lambda i: rows[i]['step_seconds']),
                'largest_step_seconds': max(x['step_seconds'] for x in rows)})
        maximum_validation = math.fsum(max(r['rows'][i+1]['gradient_validation_clip_seconds'] for r in result['per_rank']) for i in range(6))
        arms[arm] = {'measured_loop': result['measured_loop'], 'ranks': ranks, 'per_update_observations': per_update,
            'verification_validation_clip_optimistic_removal_seconds': maximum_validation,
            'verification_validation_clip_optimistic_time_fraction': maximum_validation/result['measured_loop']['seconds'],
            'verification_validation_clip_limit': 'Sum of per-update maximum validation wall intervals, not demonstrated removable time; finite checks/norm/clip remain semantically required, only repeated export/hash overhead is a possible future separate recipe decision.',
            'source_admission_reused': True, 'receipt_wall_seconds': receipt['wall_seconds']}
    profiles = read(HERE/'e2b-gelu-product-local-profile-readout-resume-20261008-result-v1.json')
    census = read(HERE/'e2b-local-sft-kernel-census-resume-20261008-result-v1.json')
    selected = read(HERE/'e2b-selected-profile-readout-resume-20261008-result-v1.json')
    local = {}
    for arm in ('native', 'fused'):
        c = census['arms'][arm]; p = profiles['arms'][arm]; groups = c['groups']
        softmax_forward = [x for x in groups if x['name'].startswith('fused_forward(')]
        softmax_backward = [x for x in groups if x['name'].startswith('recompute_vjp(')]
        gemm = [x for x in groups if 'cutlass::' in x['name'] or 'cublas' in x['name']]
        compat = [x for x in groups if 'cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_' in x['name']]
        def group(items):
            total = math.fsum(x['kernel_sum_us'] for x in items)
            return {'kernel_events': sum(x['events'] for x in items), 'kernel_sum_us': total,
                'fraction_of_local_raw_kernel_sum': total/c['kernel_sum_us'],
                'raw_kernel_names': [x['name'] for x in items]}
        reduced = [{k: x[k] for k in ('scope_kind', 'key', 'kernels', 'kernel_sum_us', 'CPU_sum_us', 'CPU_operator_count')}
            for x in p['groups']]
        local[arm] = {'scope': 'World1/GPU1 SM120, original all6 B1 microbatches in one update, no DDP; original module widths35 layers, native versus unselected GELU fusion profiler arms. Kernel sums are diagnostic, no sixrank speed or DRAM claim.',
            'GPU': p['GPU'], 'coverage': p['coverage'], 'softmax_forward': group(softmax_forward),
            'softmax_backward': group(softmax_backward), 'cutlass_or_cublas': group(gemm),
            'compatibility_s1688_64x64_kernel_group': group(compat),
            'module_and_API_groups': reduced, 'copy_events': p['memory_copy_and_memset'],
            'fullsix_global_objective_or_instruction_identity_inferred': False,
            'groups_may_overlap_cannot_add_module_and_operator_costs': True}
    source_paths = [ROOT/'benchmarks/training_perf/sft.py', ROOT/'benchmarks/training_perf/selective_checkpointing.py',
        ROOT/'benchmarks/training_perf/softmax_backward.cu', ROOT/'benchmarks/training_perf/fused_softmax.py',
        HERE/'e2b_softmax_resource_sft_resume_20261008.py', Path(__file__)]
    for path in source_paths: pin(path)
    assert raw['native']['source_sha256'] == pins[str(ROOT/'benchmarks/training_perf/sft.py')]
    candidate_runtime = admission['runtime_witnesses']['forward_interleave']['softmax']
    assert [x['rank'] for x in candidate_runtime] == list(range(6))
    actual_dispatch = [{'rank': x['rank'], 'candidate_active': x['candidate_active'], 'calls':x['calls'],
        'capability':x['capability'], 'backward_native':x['backward_arithmetic_native'],
        'cached_forward_native':x['cached_forward_arithmetic_native']} for x in candidate_runtime]
    fw_fraction = local['native']['softmax_forward']['fraction_of_local_raw_kernel_sum']
    bw_fraction = local['native']['softmax_backward']['fraction_of_local_raw_kernel_sum']
    result = {'schema':'e2b_SFT_critical_path_and_headroom_audit_v1',
        'status':'ADMITTED_PHASE_EVIDENCE_WITH_UNRESOLVED_CRITICAL_RANK',
        'evidence_sha256':pins, 'exact_state_and_trajectory_admission_reused':True,
        'controlled_pair':{k:admission['performance'][k] for k in ('throughput_change_pct','time_change_pct','energy_change_pct','positive_throughput_gain')},
        'arms':arms,'actual_forward_only_dispatch':actual_dispatch,'retained_local_profiles':local,
        'selected_SM89_source_coverage':selected['coverage'],
        'selected_SM89_profile_scope':{'rank':2,'status':selected['status'],'all12_selectedNorm_reference_rows_exact':selected['all12_selectedNorm_reference_rows_exact'],
            'device_time':selected['device_time'],'earlier_source95_failures_retained':True},
        'source_phase_contract':{'before_step':'One allrank barrier plus CUDA synchronize; all measured rows begin after it.',
            'forward':'CUDA-synchronized own forward wall includes original selected head/NLL and host dispatch; no explicit barrier inserted at the forward/backward boundary.',
            'backward':'loss.backward plus CUDA synchronize includes recomputation, local VJPs, DDP collectives and waits; it is not exclusive local GPU time.',
            'validation':'Every100 gradient finite check/fullCPU byte hash/norm/clip; update1 gradient export after step.',
            'optimizer':'Original optimizer.step plus synchronize.',
            'final_barrier':'End-of-step allrank barrier/synchronize separately timed; short residual does not imply DDP/reduction is cheap.',
            'loop':'Rank-max covering sixupdate interval includes inter-update snapshots, checks, rankJSON and barriers; excludes warmup/setup/finalexport.'},
        'supported_rank_observation':'Ranks1 and5 (SM120) have the longest forward in every update. Across-rank forward differences largely reverse inside backward; scalar wall phases do not locate the last useful gradient producer or separate NCCL compute/communication/wait.',
        'conditional_local_kernel_scenarios':[{'operation':'dense softmax forward','local_kernel_fraction':fw_fraction,'hypothetical_API_time_reduction':.10,
            'conditional_local_kernel_only_speed_ratio':1/(1-.1*fw_fraction),'sixrank_speed_prediction':False},
            {'operation':'dense softmax backward','local_kernel_fraction':bw_fraction,'hypothetical_API_time_reduction':.10,
            'conditional_local_kernel_only_speed_ratio':1/(1-.1*bw_fraction),'sixrank_speed_prediction':False}],
        'best_supported_next_experiment':{'decision':'Identify which actual rank-local backward segment gates synchronized training before selecting another elementwise/kernel candidate.',
            'scope':'One current unchanged sixrank warmup+update1 diagnostic, raw Chrome CUDA+CPU timelines on rank1 (SM120 slow-forward candidate) and rank4 (SM89 comparator), or equivalent source-bound perbucket producer/collective timestamps. Preserve all12 firsttwo loss/full100grad hashes. Raw export only, no FunctionEvent decoding/shapes/stacks that caused earlier cost overhead.',
            'resource_proposal':'All GPUs0–5 exclusive; same26CPU/208GiB/full-current GPUcaps, worker<=170/queue180seconds; parent may admit only after prospective source/reader scope. No new manifest or dispatch prepared here.',
            'analysis':'Unique correlation/External-ID host joins, actual sameOS source scope where present, separate compute kernels/NCCL and exposed idle intervals on common timestamps; retain unmapped sources/strict95 failures. Do not equate NCCL duration to PCIe wire utilization.',
            'expected_whole_training_gain':'UNRESOLVED; this diagnostic itself has no promised speed gain. Need rank-local compute vs collective overlap before defensible Amdahl prediction.',
            'later_candidate_priority':'SM120 dense attention softmax/BMM has largest retained local avoidable kernel budget. Keep original packed SM120 arithmetic mismatch and strict compact dQ failure separate; any arithmetic-changing compact/layout path needs same-input higher-precision qualification. Do not repeat unselected pairedMul/GELU solely for noise.'},
        'limits':['The current FW schedule pair shows one matched pilot +0.5025% throughput; no repeatability/statistical interval establishes a durable new best.',
            'Local dense softmax25.69% share is not a sixrank critical-path share. Local GEMM compatibility names alone do not identify a primitive or an achievable native-SM120 gain.',
            'Perphase rank maxima are not additive; rank0/1/5 last step arrival is not proof that rank dominates useful device work.',
            'Existing local strict source coverage remains39.2%/57.8%, both below95%; temporal cross-thread join100% is explicitly an alternative, not promotion.',
            'Useful FLOPs and nominal MFU are ledger estimates; device DRAM/PCIe traffic for current candidate/all6 remains unmeasured.',
            'Old compact strict numerical failure and old44 inconclusive verdict remain. This audit does not alter heldout qualification or infer hardware limits/convergence.'],
        'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'JSON_bytes_read':bytes_read,
            'framework_imports':0,'GPU_calls':0,'raw_profile_events_parsed':0,'tensor_payload_reads':0}}
    output=HERE/'e2b_sft_critical_path_resume_20261008.json'
    with output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':result['status'],'path':str(output),'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
        'CPU_resources':result['CPU_resources'],'native_seconds':arms['native']['measured_loop']['seconds'],
        'candidate_seconds':arms['forward_interleave']['measured_loop']['seconds']}))


if __name__=='__main__':main()
