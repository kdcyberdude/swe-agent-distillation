"""CPU-only independent audit of the failed controller's completed captures."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_case1_local_capture_resume_20261009_v1'
STEM = 'sft31-current-case1-'
POLICY = {'bf16_ulp_multiplier': 1.5, 'global_rms_allowance': 1e-6, 'row_rmse_multiplier': 0.0045}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def entries(path):
    with Path(path).open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        require(0 < size <= 1024 * 1024, 'Bounded safetensors header')
        return 8 + size, json.loads(stream.read(size))


def array(path, name):
    import numpy as np
    offset, items = entries(path)
    item = items[name]
    dtype = {'BF16': '<u2', 'F32': '<f4', 'F64': '<f8', 'BOOL': '?'}[item['dtype']]
    left, right = item['data_offsets']
    require(right-left == math.prod(item['shape']) * np.dtype(dtype).itemsize, 'Exact retained array extent')
    return np.memmap(path, mode='r', dtype=dtype, offset=offset+left, shape=item['shape'])


def values(raw):
    import numpy as np
    return (raw.astype(np.uint32) << 16).view(np.float32) if raw.dtype == np.dtype('<u2') else np.asarray(raw)


def audit():
    import numpy as np
    launch, receipt, job = [read(JOB / n) for n in ('launch.json', 'receipt.json', 'job.json')]
    old_ap = HERE / 'sft31-current-case1-local-capture-resume-20261009-admitted-plan-v1.json'
    old_mf = HERE / 'sft31-current-case1-local-capture-resume-20261009-manifest-admitted-v1.json'
    require(job == read(old_mf) and sha(JOB/'job.json') == launch['job_sha256'], 'Actual immutable job binding')
    expanded = [s.replace('{output}', str(JOB/'worker')) for s in job['command']]
    require(launch['command'] == receipt['command'] == expanded and job['label'] == receipt['label'] == JOB.name,
            'Actual executed argv/label')
    require(receipt['exit_code'] == 1 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] < 300, 'Preserved bounded C1 receipt')
    require(job['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6)) and len(launch['uuids']) == 6
            and job['cpu_threads'] == 18 and job['worker_threads'] == 3 and job['max_ram_gib'] == 48
            and job['max_gpu_memory_mib'] == {str(i): 8192 for i in range(6)}, 'Actual capture allocation')
    require(job['source_sha256'] == launch['source_sha256']
            == {**read(old_ap)['source_sha256'], str(old_ap): sha(old_ap)}, 'Executed source closure')
    inventory = {str(JOB/n): sha(JOB/n) for n in ('job.json', 'launch.json', 'receipt.json', 'log.txt')}
    inventory[str(old_mf)] = sha(old_mf)
    for path, digest in job['source_sha256'].items():
        snapshot = JOB/'sources'/digest
        require(sha(path) == sha(snapshot) == digest, 'Current and archived source identity: '+path)
        inventory[path] = digest
        inventory[str(snapshot)] = digest
    log = (JOB/'log.txt').read_text()
    require('IndexError: list index out of range' in log and 'line 461, in controller' in log,
            'Retained controller case-index postprocessing failure')
    lengths = [1037, 1025, 1024, 2047, 2051, 1023]
    pairs, retained_bytes = [], 0
    for rank in range(6):
        arms, results = {}, {}
        for mode in ('control', 'candidate'):
            base = JOB/'worker'/mode
            results[mode] = read(base/f'rank{rank}.result.json')
            local = read(base/f'rank{rank}.local.json')
            r = results[mode]
            require(r['rank'] == local['rank'] == rank and r['mode'] == local['mode'] == mode
                    and len(r['cases']) == 1, 'All twelve complete rank results')
            case = r['cases'][0]
            require(case['case'] == 1 and case['tokens'] == lengths[rank] and case['input_requires_grad'] is False
                    and 0 < case['allocator_peak_bytes'] <= 5*2**30, 'Unchanged original case and Torch resource bound')
            require(local['status'] == 'CURRENT_CASE1_LOCAL_PRE_REDUCTION_AND_ACTUAL_ATTENTION_ROPE_CAPTURED'
                    and local['original_gate_changed'] is False and local['accuracy_assessed'] is False,
                    'Actual readonly local captures')
            payload = base/f'rank{rank}.local.safetensors'
            require(local['payload'] == {'path': str(payload), 'sha256': sha(payload), 'bytes': payload.stat().st_size}
                    and payload.stat().st_size <= 128*2**20, 'Actual retained payload binding')
            records = local['records']
            require([x['event_index'] for x in records] == list(range(len(records)))
                    and len({x['name'] for x in records}) == len(records), 'Actual local record order')
            retained = {x['name']: x for x in records if x['payload_retained']}
            require(set(entries(payload)[1]) == set(retained), 'Exactly the observed retained boundaries')
            for name, record in retained.items():
                raw = array(payload, name)
                require(list(raw.shape) == record['layout']['shape']
                        and hashlib.sha256(memoryview(raw)).hexdigest() == record['raw_SHA256'], 'Raw captured boundary: '+name)
            require(len([x for x in records if x['name'].startswith('pre_reduce.')]) == 6, 'Six local pre-reduction matrices')
            arms[mode] = local
            for path in (base/f'rank{rank}.result.json', base/f'rank{rank}.local.json', payload):
                inventory[str(path)] = sha(path)
            retained_bytes += payload.stat().st_size
        require(results['control']['cases'][0]['initial_adapter_sha256'] == results['candidate']['cases'][0]['initial_adapter_sha256']
                and results['control']['loader_proof']['projections'] == results['candidate']['loader_proof']['projections']
                and results['control']['loader_proof']['managed_frozen_projection_count'] == 13
                and results['candidate']['loader_proof']['managed_frozen_projection_count'] == 0,
                'Common represented local frozen state and original distinct owner topology')
        a, b = arms['control']['records'], arms['candidate']['records']
        require([x['name'] for x in a] == [x['name'] for x in b]
                and all(x['layout'] == y['layout'] for x, y in zip(a, b)), 'Same observed boundary layouts/order')
        different = [x['name'] for x, y in zip(a,b) if x['raw_SHA256'] != y['raw_SHA256']]
        pairs.append({'rank': rank, 'tokens': lengths[rank], 'initial_adapter_SHA256': results['control']['cases'][0]['initial_adapter_sha256'],
                      'first_observed_different_boundary': different[0] if different else None,
                      'different_boundaries': different, 'records_per_arm': len(a), 'all_local_payload_bytes_bound': True})
    require(retained_bytes <= 2**30 and pairs[4]['first_observed_different_boundary'] == 'attention.efficient.gQ_FP32',
            'Complete retained capture and selected first observed local divergence')
    base = JOB/'worker/control'; payload = base/'rank4.local.safetensors'
    common_inputs = ('attention.leaf.Q', 'attention.leaf.K', 'attention.leaf.V', 'attention.leaf.gO',
                     'attention.efficient.Q', 'attention.efficient.K', 'attention.efficient.V', 'attention.efficient.mask',
                     'attention.efficient.gO_FP32.selected')
    casts = {}
    for name in common_inputs:
        a = array(payload, name); b = array(JOB/'worker/candidate/rank4.local.safetensors', name)
        require(a.dtype == b.dtype and np.array_equal(a,b), 'Same represented native/candidate incoming operand: '+name)
        value = values(a)
        require(np.isfinite(value).all(), 'Finite represented inputs')
        if value.dtype == np.dtype('<f4'):
            count = int(np.count_nonzero(value.view(np.uint32) & 65535))
            casts[name] = {'FP32_elements': int(value.size), 'not_exactly_BF16_representable': count}
            require(count == 0, 'Actual FP32 represented operand is an exact BF16 cast')
    for leaf, effective in (('Q','Q'), ('gO','gO_FP32.selected')):
        require(np.array_equal(values(array(payload,'attention.leaf.'+leaf)), array(payload,'attention.efficient.'+effective)), 'Actual exact FP32 cast: '+leaf)
    for name in ('K','V'):
        require(np.array_equal(np.repeat(array(payload,'attention.leaf.'+name),4,axis=1),array(payload,'attention.efficient.'+name)), 'Actual shared K/V expansion')
    mask = array(payload,'attention.efficient.mask')
    require(np.array_equal(mask[0,0], np.arange(2048)[None,:] <= np.arange(1024,2048)[:,None]), 'Actual original absolute-position causal mask')
    return {'schema': 'sft31_current_case1_metadata_audit_v2', 'status': 'ALL12_ACTUAL_CAPTURE_AND_ARCHIVE_BINDINGS_PASS',
            'capture_job': str(JOB), 'capture_receipt_exit_code': 1, 'capture_failure_retained': True,
            'capture_failure': 'Controller indexed semantic case1 into one-element cases array after both six-rank groups saved their captures.',
            'capture_finished_utc': receipt['finished_utc'], 'launch_GPU_UUIDs': launch['uuids'], 'rank_pairs': pairs,
            'represented_inputs_and_incoming_bytes_exact': True, 'actual_FP32_operands_exact_BF16_casts': casts,
            'selected_attention': {'rank':4,'original_tokens':2051,'query_heads':[20,21,22,23], 'query_absolute_start':1024,
                                   'query_tokens':1024,'key_tokens':2048,'features':512,'scale':1.0,'window':None},
            'retained_local_payload_bytes':retained_bytes,'source_and_evidence_sha256':inventory,
            'original_numerical_gate':False,'accuracy_qualified':False,'performance_qualified':False,'training_quality':'UNMEASURED',
            'scope':'First observed selected local boundary only. Exact hashes diagnose divergence; no numerical error, independent all-rank failure, causal whole-model attribution or speed claim.',
            'resource_limits_evidence':'Actual receipt has no resource violation; all saved rank allocator peaks pass. Aggregate controller RSS/NVML samples were not retained in this audit and stay unknown.'}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:
        print(json.dumps({'default_off':True,'GPU_calls':0,'framework_imports':0}));return
    require(a.output and sorted(os.sched_getaffinity(0)) == [46], 'Exact local CPU46 audit allocation')
    began=time.monotonic();start=datetime.now(timezone.utc).isoformat();report=audit()
    report['audit_resources']={'CPU_affinity':sorted(os.sched_getaffinity(0)),'math_threads':1,'wall_seconds':time.monotonic()-began,
                             'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,
                             'framework_imports':int('torch' in sys.modules)}
    require(report['audit_resources']['wall_seconds'] <= 180 and report['audit_resources']['peak_RSS_bytes'] <= 2**30
            and report['audit_resources']['framework_imports']==0,'Actual audit resource guard')
    report.update(started_utc=start,finished_utc=datetime.now(timezone.utc).isoformat(),audit_source_sha256=sha(__file__),
                  actual_argv=sys.argv)
    write(a.output,report);require(a.output.stat().st_size<=16*2**20,'Retained audit16MiB')
    print(json.dumps({'status':report['status'],'sha256':sha(a.output),'resources':report['audit_resources']}))


if __name__ == '__main__':
    main()
