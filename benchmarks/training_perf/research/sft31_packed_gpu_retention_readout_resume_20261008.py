"""Default-off stdlib readout of admitted operation or complete-update pair."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import struct
import time

from sft31_packed_gpu_retention_sft_resume_20261008 import HERE, ROOT, require, read, sha, write


def expected_binding(arm):
    operation = arm == 'operation'
    stem = 'sft31-packed-gpu-retention-' + ('operation-' if operation else '') + 'resume-20261008-'
    job = 'sft31_packed_gpu_retention_' + ('operation_resume_20261008_gpu1' if operation else arm+'_resume_20261008') + '_v2'
    return {'preparation':str(HERE/(stem+'preparation-v1.json')),
            'admitted_plan':str(HERE/(stem+'admitted-plan-v2.json')),
            'manifest':str(HERE/(stem+('manifest-v2.json' if operation else arm+'-manifest-v2.json'))),
            'job':str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/job)}


def entries(path):
    with Path(path).open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        require(0 < size < 2**24, 'Bounded safetensors header')
        header = stream.read(size)
        require(len(header) == size, 'Complete safetensors header')
        items = json.loads(header)
        items.pop('__metadata__', None)
        widths = {'BF16':2,'F32':4}
        end = 0
        for item in sorted(items.values(),key=lambda x:x['data_offsets'][0]):
            left,right = item['data_offsets']
            elements = 1
            for dimension in item['shape']:
                elements *= dimension
            require(left == end and right-left == elements*widths[item['dtype']], 'Complete contiguous typed tensor inventory')
            end = right
        require(Path(path).stat().st_size == 8+size+end, 'No missing/trailing tensor payload')
        return 8 + size, items


def tensor_sha(path, offset, item):
    left, right = item['data_offsets']
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        stream.seek(offset + left)
        remaining = right - left
        while remaining:
            block = stream.read(min(2**20, remaining))
            require(block, 'Complete retained tensor bytes')
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def actual_job(binding):
    prep_path, admitted, manifest, job = (Path(binding[k]) for k in ('preparation','admitted_plan','manifest','job'))
    prep, plan, mf = read(prep_path), read(admitted), read(manifest)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and set(plan) - set(prep) == {'root_source_admission'}, 'Explicit root GPU admission')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'source_sha256'):
            require(plan[key] == value, 'Protected GPU plan field: '+key)
    review = plan['root_source_admission']
    require(set(review) == {'path','sha256'} and sha(review['path']) == review['sha256'], 'GPU root review pin')
    require(plan['source_sha256'] == {**prep['source_sha256'], str(prep_path):sha(prep_path), review['path']:review['sha256']}, 'Exact root GPU source closure')
    closure = {**plan['source_sha256'], **plan['fixture_sha256'], str(admitted):sha(admitted)}
    template = prep['queue_templates'][job.name]
    require({k:v for k,v in mf.items() if k!='source_sha256'} == {k:v for k,v in template.items() if k!='source_sha256'},
            'Exact prepared command/environment/resources/decision')
    launch, receipt = read(job/'launch.json'), read(job/'receipt.json')
    require(read(job/'job.json') == mf and sha(job/'job.json') == launch['job_sha256']
            and mf['source_sha256'] == launch['source_sha256'] == closure, 'Exact actual manifest/archive inventory')
    for name, digest in closure.items():
        require(sha(name) == digest and sha(job/'sources'/digest) == digest, 'Pinned current/executed source or fixture')
    expanded = [x.replace('{output}',str(job/'worker')) for x in mf['command']]
    require(launch['command'] == receipt['command'] == expanded and receipt['label'] == mf['label'] == job.name
            and receipt['gpus'] == launch['gpus'] == mf['gpus'], 'Actual command/label/GPU assignment')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= mf['timeout_seconds'], 'CLOSED0 bounded actual receipt')
    require(mf['kind'] == 'diagnostic' and mf['diagnostic_timing'] is True, 'Diagnostic-only screen')
    return plan, mf, job, receipt


def operation(binding):
    require(binding == expected_binding('operation'), 'Exact prospective operation paths')
    plan, mf, job, receipt = actual_job(binding)
    require(mf['gpus'] == [1] and mf['cpu_threads'] == mf['worker_threads'] == 1
            and mf['max_ram_gib'] == 16 and mf['max_gpu_memory_mib'] == {'1':4096}
            and mf['timeout_seconds'] == 120, 'Exact operation resource contract')
    result, cleanup = read(job/'worker/operation.json'), read(job/'worker/cleanup.json')
    require(result['status'] == 'REPRESENTATIVE_BYTES_AND_NATIVE_VJP_EXACT'
            and result['plan_sha256'] == sha(binding['admitted_plan'])
            and result['quality_qualified'] is False and result['promotion'] is False
            and cleanup == {'flags_restored':True,'GPU_cache_empty':True,'host_cache_empty':True,'original_quality_failures_waived':False}, 'Actual operation status/restoration')
    r = result['resources']
    require(r['actual_UUID'].removeprefix('GPU-').lower() == plan['target']['UUID'].removeprefix('GPU-').lower()
            and r['affinity'] == read(job/'launch.json')['cores'] and len(r['affinity']) == 1
            and 0 < r['seconds'] <= 110 and 0 < r['peak_allocated_bytes'] <= r['peak_reserved_bytes'] <= 3.5*2**30,
            'Actual operation target/bounds')
    a,b = (result['results'][arm] for arm in ('control','retain'))
    require(a['hashes'] == b['hashes'] and a['methods_restored'] is True and b['methods_restored'] is True,
            'Representative native output/packed hashes and scoped restoration')
    proof = job/'worker/same-input-native-VJP.safetensors'
    require(sha(proof) == result['proof_sha256'], 'Actual native-VJP artifact pin')
    offset, items = entries(proof)
    require(set(items) == {'control.gI','retain.gI'} and items['control.gI']['dtype'] == items['retain.gI']['dtype'] == 'BF16'
            and items['control.gI']['shape'] == items['retain.gI']['shape'] == [1,1023,21504], 'Full same-incoming BF16 native VJP shape')
    require(tensor_sha(proof,offset,items['control.gI']) == tensor_sha(proof,offset,items['retain.gI']), 'Independently rehashed native VJP exact bytes')
    return {'status':'REPRESENTATIVE_NATIVE_BYTES_AND_VJP_READOUT_VERIFIED','actual_result':result,'GPU_receipt':receipt,
            'quality_qualified':False,'automatic_promotion':False,
            'limits':'Derived-input lifecycle cost is diagnostic; no whole-update saving or PCIe wire-byte claim.'}


def pair(bindings):
    arms = {}
    for arm in ('control','retain'):
        require(bindings[arm] == expected_binding(arm), 'Exact prospective complete-update paths')
        plan,mf,job,receipt = actual_job(bindings[arm])
        require(mf['gpus'] == list(range(6)) and mf['cpu_threads'] == 24 and mf['worker_threads'] == 4
                and mf['max_ram_gib'] == 208 and mf['timeout_seconds'] == 360
                and mf['max_gpu_memory_mib'] == plan['budget']['GPU_memory_MiB'], 'Exact all-six update cap')
        result = read(job/'worker/result.json')
        require(result['world_size'] == 6 and result['uuids'] == plan['GPU_UUIDs']
                and result['trajectory'] is True and result['full_adapter_export'] is True
                and result['native_prepared_cache'] == 'gpu_only' and result['native_host_input_cache'] == 'layer'
                and result['profiled_repetition'] == 1 and result['diagnostic_timing'] is True, 'Exact selected diagnostic recipe')
        ranks = []
        for rank in range(6):
            rows = read(job/'worker'/('rank'+str(rank)+'.json'))['rows']
            state = read(job/'worker'/('rank'+str(rank)+'.training-state.json'))
            runtime = read(job/'worker'/('packed-retention-rank'+str(rank)+'.json'))
            require(len(rows) == 2 and [(x['repetition'],x['warmup'],x['optimizer_step']) for x in rows] == [(0,True,1),(1,False,1)]
                    and rows[0]['profiled'] is False and rows[1]['profiled'] is (rank == 2), 'Warmup then one complete Adam update')
            require(runtime['mode'] == arm and runtime['plan_sha256'] == sha(bindings[arm]['admitted_plan'])
                    and runtime['stats']['methods_restored'] is True and runtime['stats']['explicit_update_clears'] == 2
                    and runtime['stats']['retention_enabled'] is (arm == 'retain') and runtime['final_flags'] == [False]*5
                    and runtime['Torch_threads'] == 4 and 0 < runtime['peak_reserved_bytes'] <= runtime['allocator_cap_bytes']
                    and runtime['stats']['maximum_live_packed_bytes'] <= 306561024, 'Actual scoped cache lifecycle/flags/allocator')
            require(runtime['actual_UUID'].removeprefix('GPU-').lower() == plan['GPU_UUIDs'][rank].removeprefix('GPU-').lower()
                    and runtime['allocator_cap_bytes'] == (mf['max_gpu_memory_mib'][str(rank)]-1024)*2**20
                    and all(0 < row['peak_allocated_bytes'] <= row['peak_reserved_bytes'] <= runtime['allocator_cap_bytes'] for row in rows),
                    'Actual all-rank allocator headroom in both warmup and update')
            require(len(state['parameter_names']) == 220 and len(state['tensors']) == 880
                    and state['rank'] == rank and state['world_size'] == 6, 'All selected220 adapters and660 Adam tensors per rank')
            file = job/'worker'/('rank'+str(rank)+'.training-state.safetensors')
            offset, items = entries(file)
            expected = {name for index in range(220) for name in ('parameter_'+str(index),'optimizer_'+str(index)+'_step',
                        'optimizer_'+str(index)+'_exp_avg','optimizer_'+str(index)+'_exp_avg_sq')}
            require(set(items) == set(state['tensors']) == expected, 'Complete220 parameters/660 Adam raw state inventory')
            for name,item in items.items():
                record = state['tensors'][name]
                require(item['shape'] == record['local_shape'] and {'BF16':'torch.bfloat16','F32':'torch.float32'}[item['dtype']] == record['dtype'],
                        'Exported local state dtype/shape agrees with mesh metadata')
                if name.endswith('_step'):
                    require(item['dtype'] == 'F32' and item['shape'] == [], 'Original scalar Adam-step format')
                    with file.open('rb') as stream:
                        stream.seek(offset+item['data_offsets'][0])
                        require(struct.unpack('<f',stream.read(4))[0] == 1., 'All220 Adam steps equal1')
            _, grad_items = entries(job/'worker'/('rank'+str(rank)+'.gradients.safetensors'))
            require(set(grad_items) == {'parameter_'+str(i) for i in range(220)}
                    and all(grad_items['parameter_'+str(i)]['shape'] == state['tensors']['parameter_'+str(i)]['local_shape']
                            and grad_items['parameter_'+str(i)]['dtype'] == items['parameter_'+str(i)]['dtype'] for i in range(220)),
                    'Complete full local gradient payloads')
            ranks.append({'rows':rows,'state':state,'runtime':runtime,'state_sha256':sha(file),
                          'gradients_sha256':sha(job/'worker'/('rank'+str(rank)+'.gradients.safetensors'))})
        arms[arm] = {'result':result,'ranks':ranks,'receipt':receipt,'job':str(job),
                     'full_adapters_sha256':sha(job/'worker/adapters.full.safetensors')}
    protected = ('workload','measurement_scope','model','model_config_sha256','world_size','uuids','lora_rank','lora_alpha',
                 'precision','attention','activation_storage','checkpoint_cache','native_prepared_cache','native_host_input_cache',
                 'softmax','assignment','example_order','inputs_sha256','checkpoint_header_sha256','checkpoint_bytes')
    require(all(arms['control']['result'][k] == arms['retain']['result'][k] for k in protected), 'Matched protected objective/checkpoint/masks/assignment/precision')
    for rank in range(6):
        a,b = (arms[arm]['ranks'][rank] for arm in ('control','retain'))
        require(a['state'] == b['state'] and all(a['rows'][i]['batch_sha256'] == b['rows'][i]['batch_sha256'] for i in range(2)), 'Same full state geometry and actual batches')
    exact = all(arms['control']['ranks'][r]['state_sha256'] == arms['retain']['ranks'][r]['state_sha256']
                and arms['control']['ranks'][r]['gradients_sha256'] == arms['retain']['ranks'][r]['gradients_sha256']
                and all(arms['control']['ranks'][r]['rows'][i]['gradient_sha256'] == arms['retain']['ranks'][r]['rows'][i]['gradient_sha256']
                        and arms['control']['ranks'][r]['rows'][i]['global_loss_contribution'] == arms['retain']['ranks'][r]['rows'][i]['global_loss_contribution']
                        for i in range(2)) for r in range(6)) and arms['control']['full_adapters_sha256'] == arms['retain']['full_adapters_sha256']
    return {'status':'ONE_COMPLETE_UPDATE_PAIR_ASSESSED','arms':arms,'all_losses_gradients_final_adapters_and_Adam_bytes_exact':exact,
            'quality_qualified':False,'automatic_promotion':False,
            'limits':'Profiled complete-update screen is diagnostic. Native SDPA nondeterminism may change hashes. Existing six-update heldout criterion is not automatically reused from a one-update comparison.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--phase',choices=['operation','sft'])
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0}')
        return
    require(args.phase and args.plan and args.output and sorted(os.sched_getaffinity(0)) == [47]
            and os.environ['CUDA_VISIBLE_DEVICES'] == '', 'Explicit owned CPU47 readout')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU120s')))
    signal.alarm(120)
    stem = 'sft31-packed-gpu-retention-'+args.phase+'-readout-resume-20261008-'
    require(args.plan.resolve() == HERE/(stem+'admitted-plan-v2.json'), 'Exact CPU admitted plan')
    prep,plan = read(HERE/(stem+'preparation-v1.json')),read(args.plan)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and set(plan)-set(prep)=={'root_source_admission'}, 'CPU root admission only')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_allowed','source_sha256','operation'):
            require(plan[key]==value,'Protected CPU preparation: '+key)
    require(plan['operation'] and args.output.resolve()==Path(prep['expected_result']), 'Exact operation binding/output')
    expected_operation = expected_binding('operation') if args.phase == 'operation' else {arm:expected_binding(arm) for arm in ('control','retain')}
    require(prep['operation'] is None and plan['operation'] == expected_operation, 'Exact root GPU binding')
    require(plan['budget'] == {'CPU':47,'threads':1,'RAM_GiB':2,'worker_seconds':110,'external_seconds':120}, 'Exact CPU resource cap')
    review = plan['root_source_admission']
    require(set(review) == {'path','sha256'} and sha(review['path']) == review['sha256'], 'CPU root review pin')
    bindings = [expected_operation] if args.phase == 'operation' else list(expected_operation.values())
    closure = {**prep['source_sha256'], str(HERE/(stem+'preparation-v1.json')):sha(HERE/(stem+'preparation-v1.json')),
               review['path']:review['sha256']}
    for binding in bindings:
        for key in ('admitted_plan','manifest'):
            closure[binding[key]] = sha(binding[key])
    require(plan['source_sha256'] == closure, 'Exact CPU source/root/GPU closure')
    for name,digest in plan['source_sha256'].items():
        require(sha(name)==digest,'CPU source pin')
    began=time.monotonic()
    result=operation(plan['operation']) if args.phase=='operation' else pair(plan['operation'])
    result['CPU_resources']={'affinity':[47],'threads':1,'seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,'framework_imports':0}
    write(args.output,result)


if __name__=='__main__':
    main()
