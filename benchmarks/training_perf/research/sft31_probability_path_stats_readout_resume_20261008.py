"""Default-off passive statistics/gradient score comparison, with original failures retained."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

from sft31_probability_path_stats_operation_resume_20261008 import HERE, ROOT, PREP, ADMITTED, TARGET, BUDGET, KEYS, require, read, sha
from sft31_probability_path_readout_resume_20261008 import root_plan_contract, header, header_contract, array, equal_bytes, reduction_checks

CPU_PREP = HERE/'sft31-probability-path-stats-readout-resume-20261008-preparation-v1.json'
CPU_ADMITTED = HERE/'sft31-probability-path-stats-readout-resume-20261008-admitted-plan-v2.json'
MANIFEST = HERE/'sft31-probability-path-stats-resume-20261008-manifest-v2.json'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_probability_path_stats_resume_20261008_gpu1_v2'
CPU_BUDGET = dict(threads=1, RAM_GiB=2, worker_seconds=110, external_seconds=120)


def manifest_contract(manifest, launch, receipt):
    command = [str(ROOT/'benchmarks/.venv/bin/python'), str(HERE/'sft31_probability_path_stats_operation_resume_20261008.py'),
        '--run', '--plan', str(ADMITTED), '--output', '{output}']
    expanded = [x.replace('{output}', str(JOB/'worker')) for x in command]
    require(manifest['label'] == receipt['label'] == JOB.name and manifest['command'] == command
        and launch['command'] == receipt['command'] == expanded, 'Exact actual statistics-score argv/label')
    require(manifest['kind'] == 'diagnostic' and manifest['diagnostic_timing'] is True
        and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [1]
        and manifest['cpu_threads'] == manifest['worker_threads'] == 1 and manifest['max_ram_gib'] == 8
        and manifest['timeout_seconds'] == 180 and manifest['max_gpu_memory_mib'] == {'1':4096}
        and manifest['environment'] == {'CUBLAS_WORKSPACE_CONFIG':':4096:8'}, 'Exact diagnostic resources')
    require(receipt['reason'] == 'completed' and receipt['exit_code'] == 0 and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 180, 'Original receipt/cost/resource gate')
    require(len(launch['cores']) == 1 and launch['environment']['CUDA_VISIBLE_DEVICES'] == TARGET['UUID']
        and launch['environment']['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'Actual GPU1/CPU1 route')


def runtime_contract(runtime, op, launch, plan_digest):
    require(runtime['schema'] == 'sft31_statistics_vs_gradient_score_operation_v1'
        and runtime['plan_sha256'] == plan_digest and runtime['scope'] == op['scope'], 'Exact worker schema/scope')
    for key in ('source_sha256','fixture_sha256','reference_sha256'):
        require(runtime[key] == op[key], 'Original immutable inventory: '+key)
    require(runtime['training_calls'] == runtime['optimizer_calls'] == 0
        and all(runtime[k] is False for k in ('hybrids_executed','complete_VJP_qualified','quality_qualified',
            'performance_comparison','automatic_promotion'))
        and runtime['original_same_score_bridge_qualification_failed'] is True, 'Original narrow failure-retaining scope')
    require(runtime['original_gradient_score_loaded_bridge_failure_retained'] == op['previous_failed_bridge']
        and runtime['control_original_baseline_and_bridge_reused'] == op['control_reuse'], 'Exact reuse of prior bridges')
    r = runtime['resources']
    require(r['CPU_affinity'] == launch['cores'] and r['Torch_threads'] == r['Torch_interop_threads'] == 1
        and r['GPU_capability'] == TARGET['GPU_capability'] and r['visible_UUID'] == TARGET['UUID'], 'Actual device/thread identity')
    require(0 < runtime['wall_seconds'] <= 170 and 0 < r['peak_RSS_bytes'] <= 8*2**30
        and 0 < r['peak_allocated_GPU_bytes'] <= r['peak_reserved_GPU_bytes'] <= 3.5*2**30, 'Original worker resource bound')
    require(set(runtime['input_witness']) == {'Q','K','V','gO'}, 'All actual inputs observed')
    for name, witness in runtime['input_witness'].items():
        layout = op['case']['actual_operand_layouts'][name]
        require(witness['shape'] == layout['shape'] and witness['stride'] == layout['stride']
            and witness['restored_bytes_exact'] is True and len(witness['represented_bytes_sha256']) == 64,
            'Actual represented BF16 layout: '+name)


def admission(path):
    require(Path(path).resolve() == CPU_ADMITTED, 'Exact prospective CPU admission path')
    plan, prep = read(path), read(CPU_PREP)
    require(set(plan)-set(prep) == {'root_source_admission'} and prep['default_off'] is True
        and prep['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True,
        'Exact root CPU source admission')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_allowed','source_sha256','operation'):
            require(plan[key] == value, 'Frozen prospective CPU field: '+key)
    require(plan['CPU_budget'] == CPU_BUDGET and prep['operation'] is None
        and all(plan['source_sha256'].get(k) == v for k,v in prep['source_sha256'].items()), 'Original CPU source/resources')
    for name,digest in plan['source_sha256'].items(): require(sha(name) == digest, 'Reader source changed: '+name)
    review = plan['root_source_admission']
    require(set(review) == {'path','sha256'} and sha(review['path']) == review['sha256'], 'Actual root CPU review')
    binding = plan['operation']
    require(set(binding) == {'preparation','admitted_plan','manifest','job'}
        and binding['preparation'] == {'path':str(PREP),'sha256':sha(PREP)}
        and binding['admitted_plan']['path'] == str(ADMITTED)
        and binding['manifest']['path'] == str(MANIFEST) and binding['job'] == str(JOB), 'Exact operation binding')
    for key in ('admitted_plan','manifest'):require(sha(binding[key]['path']) == binding[key]['sha256'], 'Root GPU binding changed')
    op, gpu_prep, manifest = read(ADMITTED), read(PREP), read(MANIFEST)
    root_plan_contract(gpu_prep, op)
    require(op['target'] == TARGET and op['budget'] == BUDGET and op['keys'] == KEYS, 'Original target/resources/keys')
    launch, receipt = read(JOB/'launch.json'), read(JOB/'receipt.json')
    require(read(JOB/'job.json') == manifest and sha(JOB/'job.json') == binding['manifest']['sha256'] == launch['job_sha256'],
        'Exact queued manifest identity')
    manifest_contract(manifest,launch,receipt)
    expected = {**op['source_sha256'], **op['fixture_sha256'], **op['reference_sha256'],
        str(PREP):binding['preparation']['sha256'], str(ADMITTED):binding['admitted_plan']['sha256']}
    require(manifest['source_sha256'] == launch['source_sha256'] == expected, 'Exact source/input/reference archive closure')
    for digest in set(expected.values()):require(sha(JOB/'sources'/digest) == digest, 'Archived bytes changed')
    for name,digest in expected.items():require(sha(name) == digest, 'Current original bytes changed: '+name)
    runtime = read(JOB/'worker/statistics-score.json')
    runtime_contract(runtime,op,launch,binding['admitted_plan']['sha256'])
    require(len(runtime['compiled']) == (20 if runtime['baseline_passed'] else 10), 'Original two-gang compiled-call inventory')
    for entry in runtime['compiled']:
        require(entry['registers'] > 0 and not entry['PTX_atomic_instructions']
            and 'ptx' in entry['asm'] and 'cubin' in entry['asm'], 'Compiled resource/atomic contract')
        for item in entry['asm'].values():
            artifact = Path(item['path']).resolve()
            require(artifact.is_relative_to((JOB/'worker').resolve()) and sha(artifact) == item['sha256']
                and artifact.stat().st_size == item['bytes'], 'Compiled artifact path/digest')
        if entry['kernel'] in (1,2):require(entry['BF16_MMA_instructions'], 'Original BF16 products absent')
    return plan, op, runtime, receipt


def expected_shapes(bridge):
    result = {}
    for gang in range(2):
        for field in ('statistics_scores','gradient_scores'):result[f'gang{gang}_{field}_F32'] = ('F32',[4,2047,2047])
        for field in ('row_max','denominator','centered_delta'):
            result[f'gang{gang}_{field}_F32'] = ('F32',[4,2047])
            if bridge: result[f'gang{gang}_statisticsScore_{field}_F32'] = ('F32',[4,2047])
    for arm in ('tc','statisticsScore') if bridge else ('tc',):
        for field,dtype,shape in (('P_F32','F32',[8,2047,2047]),('gV_per_head_F32','F32',[8,4,512]),
            ('gV_tile_partials_F32','F32',[8,64,4,512]),('gV_shared_F32','F32',[4,512]),('gV_selected_BF16','BF16',[4,512])):
            result[arm+'_'+field] = (dtype,shape)
    return result


def load_proof(runtime):
    import numpy as np
    info = runtime['proof']; path = Path(info['path']).resolve()
    require(path.is_relative_to((JOB/'worker').resolve()) and sha(path) == info['sha256'], 'Actual proof digest/path')
    entries,base = header(path); expected = expected_shapes(runtime['baseline_passed'])
    header_contract(entries,base,path.stat().st_size,expected)
    require(set(info['tensors']) == set(expected), 'Complete actual proof metadata')
    raw = {}; finite = True
    for name,(dtype,shape) in expected.items():
        x = array(path,name,(dtype,shape)); raw[name] = x
        require(info['tensors'][name] == dict(shape=shape,dtype='torch.bfloat16' if dtype=='BF16' else 'torch.float32',
            payload_sha256=hashlib.sha256(memoryview(x)).hexdigest()), 'Actual tensor payload digest: '+name)
        if '_scores_F32' in name:
            for row in range(2047):finite = bool(np.isfinite(x[:,row,:row+1]).all()) and finite
        else:
            flat = x.reshape(-1)
            for first in range(0,x.size,2**20):
                block = flat[first:first+2**20]
                finite = (not bool(np.any((block&0x7f80)==0x7f80)) if dtype=='BF16' else bool(np.isfinite(block).all())) and finite
    require(finite == runtime['all_allowed_proofs_finite'], 'Independent finite flag differs')
    return raw,finite


def independent_baselines(raw,op,runtime):
    old_path = op['baseline_localization_proof']['path']; records = []
    for gang,heads in enumerate(op['cohort']['reverse_head_gangs']):
        first = heads[0]-8; checks = {}
        for new,old,shape in (('probability','P_F32',[8,2047,2047]),('gV_selected','gV_per_head_F32',[8,4,512]),
            ('gV_tile_partials','gV_tile_partials_F32',[8,64,4,512])):
            before = array(old_path,'tc_'+old,('F32',shape))
            checks[new+'_exact'] = equal_bytes(raw['tc_'+old][first:first+4],before[first:first+4]); del before
        before = array(op['gradient_score_proof']['path'],f'tc_gang{gang}_scores_F32',('F32',[4,2047,2047]))
        checks['full_gradient_scores_exact'] = equal_bytes(raw[f'gang{gang}_gradient_scores_F32'],before);del before
        before = array(old_path,'tc_scores_selected_F32',('F32',[8,2047,4]))
        checks['selected_gradient_scores_exact'] = equal_bytes(raw[f'gang{gang}_gradient_scores_F32'][:,:,KEYS],before[first:first+4]);del before
        for field in ('row_max','denominator','centered_delta'):
            before = array(old_path,f'gang{gang}_{field}_F32',('F32',[4,2047]))
            checks[field+'_exact'] = equal_bytes(raw[f'gang{gang}_{field}_F32'],before);del before
        records.append(dict(gang=gang,heads=heads,checks=checks,passed=all(checks.values())))
    require(records == runtime['baseline_reproduction'], 'Independent original baseline verdict differs')
    final = {}
    for label,field,dtype in (('shared_F32_exact','gV_shared_F32','F32'),('final_BF16_exact','gV_selected_BF16','BF16')):
        before = array(old_path,'tc_'+field,(dtype,[4,512]));final[label] = equal_bytes(raw['tc_'+field],before);del before
    require(final == runtime['final_baseline_rows_exact'], 'Independent final original rows differ')
    passed = all(final.values()) and all(x['passed'] for x in records)
    require(passed == runtime['baseline_passed'], 'Complete baseline pass flag differs')
    return dict(gangs=records,final=final,passed=passed)


def bridge_checks(raw,runtime):
    records = []
    for gang,heads in enumerate(((12,13,14,15),(8,9,10,11))):
        first = heads[0]-8; checks = {}
        for label,field in (('probability','P_F32'),('gV_selected','gV_per_head_F32'),('gV_tile_partials','gV_tile_partials_F32')):
            checks[label] = equal_bytes(raw['statisticsScore_'+field][first:first+4],raw['tc_'+field][first:first+4])
        for field in ('row_max','denominator','centered_delta'):
            checks[field+'_exact'] = equal_bytes(raw[f'gang{gang}_statisticsScore_{field}_F32'],raw[f'gang{gang}_{field}_F32'])
        records.append(dict(gang=gang,heads=list(heads),checks=checks,all_outputs_exact=all(checks.values())))
    require(records == runtime['original_statistics_score_loaded_bridge'], 'Independent loaded-statistics full bridge differs')
    return records


def score_metrics(pairs):
    """All causal columns, fixed gang/head mapping, including raw signed-zero differences."""
    import numpy as np
    count = different = 0; absolute_sum = squared_sum = maximum = 0.; outlier = None
    for heads,statistics,gradient in pairs:
        require(statistics.shape == gradient.shape and statistics.shape[0] == len(heads)
            and statistics.shape[1] == statistics.shape[2], 'Same full causal score shape')
        for h,head in enumerate(heads):
            for row in range(statistics.shape[1]):
                a,b = statistics[h,row,:row+1],gradient[h,row,:row+1]
                require(bool(np.isfinite(a).all()) and bool(np.isfinite(b).all()), 'All allowed score inputs finite')
                difference = np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)
                absolute = np.abs(difference);count += row+1
                different += int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))
                absolute_sum += float(np.sum(absolute,dtype=np.float64))
                squared_sum += float(np.sum(difference*difference,dtype=np.float64))
                key = int(np.argmax(absolute));error = float(absolute[key])
                if error > maximum:
                    maximum = error;outlier = dict(query_head=head,query=row,key=key,
                        statistics_score=float(a[key]),gradient_score=float(b[key]),statistics_minus_gradient=float(difference[key]))
    return dict(allowed_elements=count,raw_F32_bits_differ=different,raw_F32_bits_exact=different==0,
        MAE=absolute_sum/count,RMS_difference=math.sqrt(squared_sum/count),maximum_absolute_difference=maximum,
        maximum_coordinate=outlier,selection='Every causal allowed column at every actual row/head; no outcome-selected exclusion')


def assess(path):
    plan,op,runtime,receipt = admission(path);raw,finite = load_proof(runtime)
    for name in ('Q','K','V','gO'):
        operand = array(op['case']['arrays'],'attention.'+name,('BF16',op['case']['actual_operand_layouts'][name]['shape']))
        require(hashlib.sha256(memoryview(operand)).hexdigest() == runtime['input_witness'][name]['represented_bytes_sha256'],
            'Same represented original operand: '+name);del operand
    baseline = independent_baselines(raw,op,runtime)
    result = dict(schema='sft31_statistics_vs_gradient_score_readout_v1',status='PASSIVE_BASELINE_OR_FINITE_FAILURE_RETAINED',
        operation_admission=plan['operation'],GPU_receipt=receipt,independent_baseline_reproduction=baseline,
        independent_all_allowed_proofs_finite=finite,original_gradient_score_loaded_bridge_failure_retained=op['previous_failed_bridge'],
        control_original_baseline_and_bridge_reused=op['control_reuse'],original_policy=op['policy'],
        full_VJP_qualified=False,training_quality_qualified=False,performance_comparison=False,automatic_promotion=False,
        hybrids_executed=False,original_same_score_bridge_qualification_failed=True)
    expected_status = 'EXACT_PASSIVE_BASELINE_SCORE_LOCALIZATION_RECORDED' if baseline['passed'] and finite else 'PASSIVE_BASELINE_OR_FINITE_FAILURE_RETAINED'
    require(runtime['status'] == expected_status, 'Original worker baseline/finite status differs')
    if not baseline['passed'] or not finite:return result
    result.update(status='EXACT_PASSIVE_BASELINE_STATISTICS_GRADIENT_SCORES_COMPARED',
        independent_original_reductions=reduction_checks(raw,('tc','statisticsScore')),
        original_statistics_score_loaded_bridge=bridge_checks(raw,runtime),
        statistics_vs_gradient_scores=score_metrics([(heads,raw[f'gang{g}_statistics_scores_F32'],raw[f'gang{g}_gradient_scores_F32'])
            for g,heads in enumerate(op['cohort']['reverse_head_gangs'])]),
        interpretation='A score mismatch establishes different represented score buffers only in the unchanged-baseline passive capture. Full loaded-score bridge equality is a separate gate; matching row maxima or denominators alone does not override probability/partial/gradient differences. Original failed bridge and strict gV gates remain; no hybrid or sole-cause attribution.')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"fixture_reads":0}');return
    require(not args.output.exists() and len(os.sched_getaffinity(0)) == 1, 'Append-only CPU1 execution')
    require(not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('OPENBLAS_NUM_THREADS') == '1', 'CPU-only bounded environment')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original110s reader bound')))
    signal.setitimer(signal.ITIMER_REAL,110);began=time.monotonic();result=assess(args.plan)
    result['CPU_resources']=dict(seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        affinity=sorted(os.sched_getaffinity(0)),framework_imports=0,GPU_calls=0,NumPy_used=True)
    require(result['CPU_resources']['peak_RSS_bytes'] <= 2*2**30 and result['CPU_resources']['seconds'] <= 110, 'Original CPU resource bound')
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(result['status'])


if __name__=='__main__':main()
