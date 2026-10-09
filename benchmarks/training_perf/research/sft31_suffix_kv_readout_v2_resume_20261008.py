"""Same suffix gates; independently reproduce actual Torch CPU F64 cast via F32."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from sft31_pivot_gq_gang_readout_resume_20261008 import HERE, ROOT, require, read, sha, argument, header
from sft31_full_kv_readout_resume_20261008 import reference_proof, metrics
from sft31_suffix_kv_operation_resume_20261008 import FIELDS, UUID

ARMS = ('native_F32_shared_sum', 'native_F64_shared_sum_only', 'explicit_probability_delta', 'explicit_saved_output_delta')
READER_FORK = {
    'original_pins': [
        {'path': str(HERE/'sft31_suffix_kv_readout_resume_20261008.py'),
         'sha256': '1da0bf0886789eb51c8e0224050fc236b2bfd46d7eb64ebf110eb19fa30cd792'},
        {'path': str(HERE/'sft31-suffix-kv-resume-20261008-readout-admitted-plan-v2.json'),
         'sha256': '0624b769ca2438cd7fbbd9908fe620e7d1b42b1638459b9a494000dddf50d495'}],
    'change': 'Only the saved CPU F64 aggregation-arm cast is reproduced via F32 then BF16; native F32 arms and direct F64 accuracy-reference rounding remain unchanged.',
    'original_accuracy_policy_unchanged': True,
    'original_worker_and_data_unchanged': True}



def expected_shapes():
    result = {}
    for i in range(2):
        prefix = f'gang{i}_'
        for n in ('native_Y', 'native_gQ'): result[prefix+n] = ('BF16', [1,4,1023,512])
        for n in ('native_gK_partial_F32', 'native_gV_partial_F32'): result[prefix+n] = ('F32', [1,1,2047,512])
        for n in ('SDPA_output_F32', 'SDPA_incoming_F32'): result[prefix+n] = ('F32', [1,4,1023,512])
        for n in ('probability_F32', 'dP_F32', 'probability_dS_F32', 'saved_output_dS_F32'):
            result[prefix+n] = ('F32', [1,4,1023,2047])
        for d in ('probability', 'saved_output'):
            result[prefix+d+'_delta_F32'] = ('F32', [1,4,1023,1])
            for o in ('gK', 'gV'): result[prefix+d+'_'+o+'_partial_F32'] = ('F32', [1,1,1023,512])
    for arm in ARMS:
        for o in ('gK', 'gV'):
            result[arm+'_'+o] = ('BF16', [1,1,1023,512])
            result[arm+'_'+o+'_precast'] = ('F64' if arm == ARMS[1] else 'F32', [1,1,1023,512])
    return result


def proof(path):
    import numpy as np
    entries, base = header(path); expected = expected_shapes()
    require(set(entries) == set(expected), 'Suffix tensor coverage differs')
    arrays, intervals = {}, []
    for n, (dtype, shape) in expected.items():
        e = entries[n]; left, right = e['data_offsets']; width = {'BF16':2,'F32':4,'F64':8}[dtype]
        require(e['dtype'] == dtype and e['shape'] == shape and type(left) is type(right) is int
            and 0 <= left < right and right-left == math.prod(shape)*width, 'Suffix header differs: '+n)
        a = np.memmap(path, mode='r', dtype={'BF16':'<u2','F32':'<f4','F64':'<f8'}[dtype], offset=base+left, shape=shape)
        for start in range(0, a.size, 2**20):
            piece = a.reshape(-1)[start:start+2**20]
            finite = not bool(np.any((piece & 0x7f80) == 0x7f80)) if dtype == 'BF16' else bool(np.isfinite(piece).all())
            require(finite, 'Suffix nonfinite: '+n)
        arrays[n] = {'array':a,'shape':shape,'dtype':dtype,'bytes_sha256':hashlib.sha256(memoryview(a)).hexdigest()}
        intervals.append((left,right))
    ordered = sorted(intervals)
    require(ordered[0][0] == 0 and all(a[1] == b[0] for a,b in zip(ordered,ordered[1:]))
        and base+ordered[-1][1] == Path(path).stat().st_size, 'Suffix exact byte coverage differs')
    return arrays


def admission(job, prespec):
    path = Path(job).resolve(); expected = prespec['actual_GPU_job']
    require(str(path) == expected['path'] and sha(path/'job.json') == expected['manifest_sha256'], 'Wrong suffix job')
    manifest, launch, receipt = [read(path/n) for n in ('job.json','launch.json','receipt.json')]
    require(sha(path/'job.json') == launch['job_sha256'] and manifest['source_sha256'] == launch['source_sha256'], 'Suffix launch source differs')
    require(manifest['kind'] == 'diagnostic' and manifest['diagnostic_timing'] is True
        and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [3]
        and manifest['cpu_threads'] == manifest['worker_threads'] == 2 and manifest['max_ram_gib'] == 8
        and manifest['timeout_seconds'] == 180 and manifest['max_gpu_memory_mib'] == {'3':4096}, 'Suffix resources differ')
    entry = str(HERE/'sft31_suffix_kv_operation_resume_20261008.py'); cmd = manifest['command']
    require(len(cmd) == 7 and cmd[:2] == [str(ROOT/'benchmarks/.venv/bin/python'),entry]
        and cmd[-1] == '--run' and argument(cmd,'--output') == '{output}', 'Suffix argv differs')
    require([v.replace('{output}',str(path/'worker')) for v in cmd] == launch['command'] == receipt['command'], 'Suffix executed argv differs')
    for n,d in manifest['source_sha256'].items(): require(sha(path/'sources'/d) == d, 'Suffix archived source changed: '+n)
    pp = argument(cmd,'--plan'); digest = manifest['source_sha256'][pp]
    require(pp == expected['admitted_plan_path'] and digest == expected['admitted_plan_sha256'], 'Suffix root operation plan differs')
    plan = read(path/'sources'/digest)
    require(plan['schema'] == 'sft31_suffix_KV_operation_plan_v1' and plan['dispatch_allowed'] is True
        and plan['preparation'] == prespec['operation_preparation']
        and plan['preparation_sha256'] == prespec['operation_preparation_sha256'], 'Suffix preparation/admission differs')
    require(sha(plan['preparation']) == prespec['operation_preparation_sha256'], 'Suffix frozen preparation changed')
    prep = read(plan['preparation'])
    for n in FIELDS: require(plan[n] == prep[n], 'Prospective suffix contract differs: '+n)
    require(plan['target'] == {'physical_GPU':3,'UUID':UUID,'GPU_capability':[8,9]}
        and plan['arms'] == list(ARMS) and plan['repeats'] == 2, 'Suffix architecture/arms/repeats differ')
    require(all(plan['source_sha256'].get(n) == d for n,d in prep['source_sha256'].items())
        and all(manifest['source_sha256'].get(n) == d for n,d in plan['source_sha256'].items()), 'Suffix closure omitted/replaced pin')
    require(receipt['reason'] == 'completed' and receipt['exit_code'] == 0 and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 180, 'Suffix receipt/cost failed')
    require(launch['environment']['CUDA_VISIBLE_DEVICES'] == UUID
        and launch['environment']['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'Suffix UUID/environment differs')
    worker = path/'worker'; require(sha(worker/'executed-plan.json') == digest, 'Suffix executed plan changed')
    runtime = read(worker/'suffix-kv.json')
    require(runtime['schema'] == 'sft31_suffix_KV_operation_result_v1' and runtime['status'] == 'completed'
        and runtime['plan_sha256'] == digest and runtime['worker_sha256'] == plan['source_sha256'][entry]
        and runtime['target'] == plan['target'] and runtime['cohort'] == plan['cohort'] and runtime['flags_restored'] is True
        and runtime['CPU_affinity'] == launch['cores'] and len(runtime['CPU_affinity']) == len(runtime['inherited_leases']) == 2
        and runtime['new_native_SDPA_calls'] == 4 and runtime['actual_native_CUDA_dP_or_delta_observed'] is False
        and runtime['complete_VJP_qualified'] is False and runtime['training_quality'] == 'UNMEASURED'
        and runtime['promotion'] is False and runtime['performance_comparison'] is False, 'Suffix runtime/scope differs')
    require(0 < runtime['wall_seconds'] <= 170 and runtime['peak_RSS_bytes'] <= 8*2**30
        and 0 < runtime['max_allocator_reserved_bytes'] <= 3.5*2**30, 'Suffix worker cost failed')
    require(set(runtime['source_snapshots']) == set(plan['source_sha256']), 'Suffix snapshot closure differs')
    for n,d in plan['source_sha256'].items():
        s = runtime['source_snapshots'][n]; q = Path(s['snapshot']).resolve()
        require(q.is_relative_to(worker.resolve()) and s['sha256'] == d and sha(q) == d, 'Suffix source snapshot changed')
    for inv in ('fixture_sha256','reference_sha256'):
        for n,d in plan[inv].items(): require(sha(n) == d, 'Suffix represented fixture/reference changed')
    a = plan['reference_admission']; require(sha(a['path']) == a['sha256'], 'Full reference admission changed')
    prior = read(a['path'])
    require(prior['schema'] == 'sft31_full_KV_FP64_readout_v1' and prior['reference_conditional_checks_pass'] is True
        and prior['case_rank'] == 3 and prior['tokens'] == 2047 and prior['complete_VJP_qualified'] is False
        and prior['reference_global_RMS'] == plan['reference_global_RMS'], 'Reference source/math/anchor admission differs')
    return path, plan, runtime, receipt


def sum_and_cast(first, second, dtype):
    import numpy as np
    from sft31_sdpa_fp64_reference_v1 import rounding
    summed = np.zeros_like(first, dtype=dtype)
    np.add(summed,first.astype(dtype),out=summed); np.add(summed,second.astype(dtype),out=summed)
    # The executed CPU .to(BF16) converts double through float before BF16 RNE.
    # References and their ideal BF16 floor still use the original direct F64 RNE.
    cast_input = summed.astype(np.float32) if dtype == np.float64 else summed
    return summed, rounding(cast_input.astype(np.float64))[1]


def analyze(job, prespec):
    import numpy as np
    from sft31_attention_tail_audit_v1 import tensor, values
    path, plan, runtime, receipt = admission(job,prespec); case = plan['case']
    refs = reference_proof(Path(case['full_KV_reference']),2047)
    require([s['repeat'] for s in runtime['stages']] == [0,1], 'Suffix requires two repeats')
    retained = {n:tensor(Path(case['retained_native_proof']),n) for n in ('Y','gQ','gK','gV')}
    incoming = tensor(Path(case['arrays']),'attention.gO')
    results, masks, previous = [], {}, None
    for stage in runtime['stages']:
        pp = Path(stage['proof']).resolve(); require(pp.is_relative_to((path/'worker').resolve())
            and sha(pp) == stage['proof_sha256'], 'Suffix proof identity differs')
        info = proof(pp); arrays = {n:d['array'] for n,d in info.items()}
        require(set(stage['tensor_metadata']) == set(info) and all(stage['tensor_metadata'][n] ==
            {'shape':d['shape'],'dtype':{'BF16':'torch.bfloat16','F32':'torch.float32','F64':'torch.float64'}[d['dtype']],
             'bytes_sha256':d['bytes_sha256']} for n,d in info.items()), 'Suffix tensor runtime differs')
        require(stage['finite'] is True and stage['native_Y_gQ_and_late_KV_retained_bytes_exact'] is True
            and stage['native_incoming_same_represented_gO'] is True and stage['causal_masked_probability_exact_zero'] is True,
            'Suffix native/semantic witness differs')
        hashes = {n:d['bytes_sha256'] for n,d in info.items()}
        if previous is not None: require(hashes == previous, 'Suffix same-implementation repeat differs')
        previous = hashes
        for i, heads in enumerate(plan['cohort']['reverse_head_gangs']):
            p = f'gang{i}_'; h = heads[0]
            require(np.array_equal(arrays[p+'native_Y'],retained['Y'][:,1024:,h:h+4].transpose(0,2,1,3))
                and np.array_equal(arrays[p+'native_gQ'],retained['gQ'][:,h:h+4,1024:]), 'Suffix native Y/gQ retained byte gate failed')
            expected_go = values(incoming[:,1024:,h:h+4].transpose(0,2,1,3)).astype(np.float32)
            require(np.array_equal(arrays[p+'SDPA_incoming_F32'].view('<u4'),expected_go.view('<u4')), 'Suffix observed incoming differs')
            ctx = stage['SDPA_saved_context_layouts'][i]
            require(set(ctx) == {'query','key','value','output','incoming'}
                and all(ctx[n]['dtype'] == 'torch.float32' for n in ctx)
                and all(ctx[n]['shape'] == [1,4,1023 if n in ('query','output','incoming') else 2047,512] for n in ctx),
                'Suffix original SDPA context geometry/precision differs')
            probability = arrays[p+'probability_F32']
            for q in range(1023): require(bool((probability[:,:,q,1025+q:] == 0).all()), 'Suffix causal mask differs')
            require(bool((probability >= 0).all()) and bool((probability <= 1).all()), 'Suffix probability range differs')
        assessed = {}
        for arm in ARMS:
            assessed[arm] = {}
            for o in ('gK','gV'):
                if arm in ARMS[:2]:
                    partials = [arrays[f'gang{i}_native_{o}_partial_F32'][...,1024:,:] for i in range(2)]
                else:
                    delta = 'probability' if arm == ARMS[2] else 'saved_output'
                    partials = [arrays[f'gang{i}_{delta}_{o}_partial_F32'] for i in range(2)]
                summed, bits = sum_and_cast(*partials,np.float64 if arm == ARMS[1] else np.float32)
                name = arm+'_'+o
                require(np.array_equal(summed.view('<u8' if arm == ARMS[1] else '<u4'),arrays[name+'_precast'].view('<u8' if arm == ARMS[1] else '<u4')),
                    'Suffix original-order precast accumulation differs: '+name)
                require(np.array_equal(bits,arrays[name]), 'Suffix executed CPU cast differs: '+name)
                if arm == ARMS[0]: require(np.array_equal(arrays[name],retained[o][:,1:2,1024:]), 'Suffix native shared late KV differs')
                report, ef, rf = metrics(refs[o+'_reference64']['array'][0,1:2,1024:],values(arrays[name][0]),
                    plan['reference_global_RMS'][o+'_reference64'],plan['policy'])
                report['executed_cast_contract'] = ('CPU F64 -> F32 RNE -> BF16 RNE' if arm == ARMS[1]
                    else 'CPU F32 -> BF16 RNE')
                if arm == ARMS[1]:
                    from sft31_sdpa_fp64_reference_v1 import rounding
                    report['direct_F64_cast_disagreements'] = int((rounding(summed)[1] != arrays[name]).sum())
                report['all_KV_heads_keys_features_assessed'] = False
                report['all_fixed_suffix_keys_features_assessed'] = True
                report['subset_RMS_does_not_change_budget'] = True
                for n in ('largest32_absolute_errors','largest32_error_rows'):
                    for c in report[n]: c['KV_head'] = 1; c['key'] += 1024
                report['all_element_violations'] = [{'KV_head':1,'key':1024+int(k),'feature':int(f),
                    'reference':float(refs[o+'_reference64']['array'][0,1,1024+k,f]),
                    'actual':float(values(arrays[name][0,0,k:k+1])[0,f])} for _,k,f in np.argwhere(ef)]
                assessed[arm][o] = report
                masks[f'repeat{stage["repeat"]}_{arm}_{o}_elements'] = ef
                masks[f'repeat{stage["repeat"]}_{arm}_{o}_rows'] = rf
        results.append({'repeat':stage['repeat'],'arms':assessed,'all_tensor_repeats_bytes_exact':True})
        del arrays,info
    return {'schema':'sft31_suffix_KV_independent_readout_v2','status':'SUFFIX_ACCURACY_ASSESSED_ORIGINAL_FAILURES_RETAINED',
        'source_fork':READER_FORK,'original_reader_failure_retained':True,
        'source_and_receipt_admitted':True,'repeats':results,'cohort':plan['cohort'],'policy':plan['policy'],
        'reference_global_RMS':plan['reference_global_RMS'],'original_failure_lineage_retained':True,
        'actual_native_CUDA_dP_or_delta_observed':False,'complete_VJP_qualified':False,'training_quality':'UNMEASURED',
        'promotion':False,'performance_comparison':False,
        'evidence':{'job':str(path),'GPU_plan_sha256':runtime['plan_sha256'],'GPU_wall_seconds':receipt['wall_seconds'],
            'reader_sha256':sha(__file__)}},masks


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--plan',type=Path); p.add_argument('--job',type=Path)
    p.add_argument('--output',type=Path); p.add_argument('--run',action='store_true'); args = p.parse_args()
    if not args.run: print(json.dumps({'dispatch_allowed':False,'Torch_imported':'torch' in sys.modules,'arrays_read':False})); return
    require(args.plan and args.job and args.output and not args.output.exists() and len(os.sched_getaffinity(0)) == 2,'Fresh two-core CPU readout required')
    began = time.monotonic(); signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(RuntimeError('Suffix CPU120s'))); signal.alarm(120)
    plan = read(args.plan); require(plan['schema'] == 'sft31_suffix_KV_CPU_readout_plan_v1' and plan['dispatch_allowed'] is True,'CPU root admission required')
    require(plan['reader_source_fork'] == READER_FORK, 'Explicit suffix reader fork required')
    for original in READER_FORK['original_pins']:
        require(sha(original['path']) == original['sha256'], 'Frozen original suffix readout lineage changed')
    for n,d in plan['source_sha256'].items(): require(sha(n) == d,'Suffix CPU source changed')
    result,masks = analyze(args.job,plan)
    import numpy as np
    output_masks = args.output.with_suffix('.failure-masks.npz'); require(not output_masks.exists(),'Fresh masks required')
    with output_masks.open('xb') as f: np.savez(f,**masks)
    result['failure_masks'] = {'path':str(output_masks),'sha256':sha(output_masks)}
    result['CPU_resources'] = {'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'GPU_calls':0,'Torch_imported':'torch' in sys.modules}
    require(result['CPU_resources']['wall_seconds'] <= 120 and result['CPU_resources']['peak_RSS_bytes'] <= 2*2**30
        and not result['CPU_resources']['Torch_imported'],'Suffix CPU resource/framework cap failed')
    with args.output.open('x') as f: json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
    signal.alarm(0); print(json.dumps({'status':result['status'],'CPU_resources':result['CPU_resources']}))


if __name__ == '__main__': main()
