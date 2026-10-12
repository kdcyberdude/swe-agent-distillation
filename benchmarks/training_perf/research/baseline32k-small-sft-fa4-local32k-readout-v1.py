"""Default-off closed FA4 metadata reader; no tensor, framework or GPU access."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='baseline32k-small-sft-fa4-local32k-'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-FA4-local32K-SM120-v1'
OUT=HERE/(PREFIX+'readout-v1.json')

def read(path):
    path=Path(path)
    if path.suffix!='.json' or path.stat().st_size>2**20:raise ValueError('Bounded JSON metadata only')
    return json.loads(path.read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ref(path):return dict(path=str(path),sha256=digest(path))
def require(value,message):
    if not value:raise ValueError(message)
def metrics(rows):
    keys=('passed','finite','whole_reference_zero','relative_L2','maximum_absolute_delta',
        'coordinate_outliers','zero_reference_rows','changed_zero_reference_rows')
    return {name:{key:row[key] for key in keys} for name,row in rows.items()}
def axes(name,index):
    dims=(1,32212,8,256) if name=='Y' else (1,8,32212,256) if name=='dQ' else (1,1,32212,256)
    result=[]
    for dimension in reversed(dims):result.append(index%dimension);index//=dimension
    require(index==0,'Saved outlier index belongs to its actual tensor')
    return list(reversed(result))

def build():
    receipt=read(JOB/'receipt.json');summary=read(JOB/'worker/summary.json')
    worker=read(JOB/'worker/worker.result.json');case=read(JOB/'worker/fa4-local32k.result.json')
    job=read(JOB/'job.json');launch=read(JOB/'launch.json');child=read(JOB/'worker/worker.launch.json')
    ap_path=HERE/(PREFIX+'admitted-v1.json');ap=read(ap_path);prep=read(HERE/(PREFIX+'PREP-v1.json'))
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['timed_out'] is False,
        'Naturally closed operational diagnostic')
    require(summary['passed'] is True and summary['worker_exit_code']==0 and worker['passed'] is True,
        'Controller and real child operational completion; numerical decision remains separate')
    require(launch['job_sha256']==digest(JOB/'job.json') and child['plan_sha256']==digest(ap_path)
        and launch['pid']==child['controller_pid'] and child['pid']==worker['PID']
        and job['label']==receipt['label']==ap['job_label'] and job['gpus']==list(range(6))
        and worker['physical_gpu']==0 and worker['GPU_UUID']==ap['GPU_UUIDs'][0]
        and worker['SM']==[12,0] and worker['root_attempt']==ap['root_admission']['attempt_id'],
        'Original queue/PID/AP/actual SM120 physical GPU joins')
    require(digest(ap['root_admission']['review']['path'])==ap['root_admission']['review']['sha256'],
        'Exact retained root review descriptor')
    row=worker['completed_cases'];require(len(row)==1 and row[0]['label']=='fa4-local32k'
        and Path(row[0]['path'])==JOB/'worker/fa4-local32k.result.json'
        and row[0]['sha256']==digest(row[0]['path'])
        and summary['worker_result']==ref(JOB/'worker/worker.result.json'),'Actual case and worker content identities')
    require(case['source_sha256']==ap['source_sha256']==prep['source_sha256']
        and all(job['source_sha256'].get(path)==sha for path,sha in ap['source_sha256'].items())
        and launch['source_sha256']==job['source_sha256'],'Recorded source maps agree; no dependency or tensor rehash')
    require(case['fixture_payload_sha256']==ap['represented_payload_sha256']
        and case['fixture_manifest']==worker['fixture_manifest']==ap['fixture_manifest']
        and case['deterministic_algorithms'] is False and case['policy']==ap['policy'],
        'Same represented fixture, ordinaryFalse and original declared bounds')
    require(case['native_agreement_pass'] is False and case['operation_numerical_qualified'] is False,
        'Retain actual failed numerical decision')
    blocks={}
    for family,rows in case['per128_query_block_dQ'].items():
        active=[row for row in rows if row['reference_nonzero']]
        blocks[family]=dict(total_blocks=len(rows),nonzero_reference_blocks=len(active),active_blocks=active,
            zero_reference_changed_blocks=sum(bool(row['candidate_nonzero']) for row in rows if not row['reference_nonzero']))
    outliers={family:{name:[dict(row,axes=axes(name,row['flat_index']))
        for row in metric['largest32_absolute_errors'][:3]] for name,metric in rows.items()}
        for family,rows in case['comparisons_to_FP32'].items()}
    return dict(schema='actual_current32K_local_FA4_readout_v1',source=ref(Path(__file__).resolve()),
        actual=dict(exit_code=receipt['exit_code'],queue_wall_seconds=receipt['wall_seconds'],
            finished_utc=receipt['finished_utc'],controller_seconds=summary['seconds'],worker_seconds=worker['seconds'],
            operation_seconds=case['seconds'],reference_comparison_seconds=case['reference_comparison_seconds'],
            physical_gpu=0,SM=worker['SM'],peak_reserved_bytes=case['peak_reserved_bytes'],
            controller_peak_incremental_GPU0_MiB=summary['peak_incremental_GPU0_MiB'],
            aggregate_RSS_bytes=summary['peak_aggregate_RSS_bytes']),
        joins_verified=True,metadata_only_refs={name:ref(JOB/name) for name in
            ('receipt.json','job.json','launch.json','worker/worker.launch.json','worker/summary.json','worker/worker.result.json','worker/fa4-local32k.result.json')},
        admission=ref(ap_path),root_review=ap['root_admission']['review'],PREP=ref(HERE/(PREFIX+'PREP-v1.json')),
        operational_pass=True,native_agreement_pass=False,operation_numerical_qualified=False,
        comparisons_to_native={name:metrics(rows) for name,rows in case['comparisons_to_native'].items()},
        comparisons_to_FP32={name:metrics(rows) for name,rows in case['comparisons_to_FP32'].items()},
        repeatability=dict(native=metrics(case['native_repeat']),
            FA4={name:metrics(rows) for name,rows in case['window_repeat'].items()},exactness_is_diagnostic=True),
        largest3_absolute_errors_to_FP32=outliers,dQ_query_block_scope=blocks,
        represented_fixture_sha256=case['fixture_payload_sha256'],fixture_provenance='Candidate first warmup, rank2/layer33; actual computation on GPU0.',
        mask_source_derived=True,mask_captured=False,FA4_parameters=case['FA4_parameters'],
        policy_unchanged=True,ordinary_deterministic=False,incoming_norm_FP32=case['incoming_norm_FP32'],
        interpretation='Operational completion and repeatability passed. All native and FA4 absolute coordinate gates failed; native gradient L2 remains within original limits, while FA4 gradient L2 also fails. Largest saved FA4 gradient errors are near the sequence end. Only the final47 query rows carry incoming gradients, so this cannot by itself establish a tail-kernel cause or generalize to other incoming support.',
        compile_phase_seconds=None,cold_import_seconds=None,phase_times_scope='Separate phase times were not published; overall and reference/comparison times are observed.',
        actual_dispatch_or_profiler=None,cleanup_scope='Controller and child exited naturally; no independent post-closure GPU-owner query performed by this reader.',
        next_timing_dispatch_allowed=False,training_quality_qualified=False,performance_qualified=False,
        useful_MFU=None,whole_training_speedup=None,tensor_payload_or_state_bytes_read=0,framework_imports=0,GPU_calls=0)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--read-closed',action='store_true')
    if parser.parse_args().read_closed:
        value=build()
        with OUT.open('x') as file:json.dump(value,file,indent=2,allow_nan=False);file.write('\n')
        print(json.dumps(dict(path=str(OUT),sha256=digest(OUT),operational_pass=True,numerical_pass=False)))
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_reads":0}')
