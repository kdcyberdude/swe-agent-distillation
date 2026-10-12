"""Default-off closed metadata reader; no framework, operand or state bytes."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='baseline32k-small-sft-window32k-diagnostic-'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-local32K-window-diagnostic-AD102-v2'
OUT=HERE/(PREFIX+'readout-v2.json')

def read(path):return json.loads(Path(path).read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ref(path):return dict(path=str(path),sha256=digest(path))
def require(value,message):
    if not value:raise ValueError(message)
def metrics(rows):
    keys=('passed','finite','whole_reference_zero','relative_L2','maximum_absolute_delta','coordinate_outliers')
    return {name:{key:row[key] for key in keys} for name,row in rows.items()}

def build():
    receipt=read(JOB/'receipt.json');summary=read(JOB/'worker/summary.json')
    worker=read(JOB/'worker/worker.result.json');case=read(JOB/'worker/window32k.result.json')
    job=read(JOB/'job.json');launch=read(JOB/'launch.json');child=read(JOB/'worker/worker.launch.json')
    ap_path=HERE/(PREFIX+'admitted-v2.json');ap=read(ap_path);prep=read(HERE/(PREFIX+'PREP-v2.json'))
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['timed_out'] is False,
        'Naturally closed successful diagnostic; no active observation')
    require(summary['passed'] is True and summary['worker_exit_code']==0 and worker['passed'] is True,
        'Controller and real child operational completion')
    require(launch['job_sha256']==digest(JOB/'job.json') and child['plan_sha256']==digest(ap_path)
        and launch['pid']==child['controller_pid'] and child['pid']==worker['PID']
        and job['label']==receipt['label']==ap['job_label'] and job['gpus']==list(range(6))
        and worker['physical_gpu']==2 and worker['GPU_UUID']==ap['GPU_UUIDs'][2]
        and worker['root_attempt']==ap['root_admission']['attempt_id'],'Retained original queue/PID/AP/rank joins')
    require(digest(ap['root_admission']['review']['path'])==ap['root_admission']['review']['sha256'],
        'Exact retained root review descriptor')
    row=worker['completed_cases'];require(len(row)==1 and row[0]['label']=='window32k'
        and Path(row[0]['path'])==JOB/'worker/window32k.result.json'
        and row[0]['sha256']==digest(row[0]['path']),'Retained case content identity')
    require(case['source_sha256']==ap['source_sha256']==prep['source_sha256']
        and all(job['source_sha256'].get(path)==sha for path,sha in ap['source_sha256'].items())
        and launch['source_sha256']==job['source_sha256'],'Recorded admitted/worker/queue source maps agree; no payload rehash')
    require(case['fixture_payload_sha256']==ap['represented_payload_sha256']
        and case['fixture_manifest']==worker['fixture_manifest']==ap['fixture_manifest']
        and case['deterministic_algorithms'] is False and case['policy']==ap['policy'],
        'Same represented fixture, ordinaryFalse and original declared bounds')
    blocks={}
    for name,rows in case['per128_query_block_dQ'].items():
        active=[row for row in rows if row['reference_nonzero']]
        blocks[name]=dict(total_blocks=len(rows),nonzero_reference_blocks=len(active),
            active_blocks=active,zero_reference_changed_blocks=sum(bool(row['candidate_nonzero'])
                for row in rows if not row['reference_nonzero']))
    native=read(Path(read(HERE/'baseline32k-small-SFT-native-window-pilot-PREP-v1.json')['baseline']['directory'])/'result.json')
    pilot_path=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-native-window32K-pilot-v1/worker/result.json'
    pilot=read(pilot_path)
    keys=('inputs_sha256','model_config_sha256','source_sha256','assignment','example_order','trajectory','checkpoint_cache')
    require(all(native[key]==pilot[key] for key in keys),'Same original full-pilot recipe identities')
    boundary=[]
    for rank,(a,b) in enumerate(zip(native['per_rank'],pilot['per_rank'])):
        require(a['rank']==b['rank']==rank and a['initial_adapter_sha256']==b['initial_adapter_sha256']
            and a['parameter_names']==b['parameter_names'],'Same rank and initial adapter/order identities')
        for x,y in zip(a['rows'],b['rows']):
            require(all(x[key]==y[key] for key in ('repetition','input_tokens','target_tokens','optimizer_step')),
                'Same document/reset/update supervision metadata')
        boundary.append(dict(rank=rank,native_gradient_sha256=a['rows'][1]['gradient_sha256'],
            candidate_gradient_sha256=b['rows'][1]['gradient_sha256'],
            first_warmup_loss_delta=b['rows'][0]['global_loss_contribution']-a['rows'][0]['global_loss_contribution'],
            same_primal_loss_after_reset=(a['rows'][0]['global_loss_contribution']==a['rows'][1]['global_loss_contribution']
                and b['rows'][0]['global_loss_contribution']==b['rows'][1]['global_loss_contribution'])))
    require(len(boundary)==6 and len({r['native_gradient_sha256'] for r in boundary})==1
        and len({r['candidate_gradient_sha256'] for r in boundary})==1,'Both complete DDP runs have all-rank replicated preclip hashes')
    return dict(schema='actual_current32K_local_window_diagnostic_readout_v2',source=ref(Path(__file__).resolve()),
        actual=dict(exit_code=receipt['exit_code'],wall_seconds=receipt['wall_seconds'],finished_utc=receipt['finished_utc'],
            worker_seconds=worker['seconds'],operation_seconds=case['seconds'],physical_gpu=2,
            peak_reserved_bytes=case['peak_reserved_bytes'],controller_peak_incremental_GPU2_MiB=summary['peak_incremental_GPU2_MiB'],
            aggregate_RSS_bytes=summary['peak_aggregate_RSS_bytes']),
        joins_verified=True,metadata_only_refs={name:ref(JOB/name) for name in
            ('receipt.json','job.json','launch.json','worker/worker.launch.json','worker/summary.json','worker/worker.result.json','worker/window32k.result.json')},
        admission=ref(ap_path),root_review=ap['root_admission']['review'],
        comparisons_to_native={name:metrics(rows) for name,rows in case['comparisons_to_native'].items()},
        repeatability=dict(native=metrics(case['native_repeat']),
            windows={name:metrics(rows) for name,rows in case['window_repeat'].items()},
            exact_observed=True,exactness_is_diagnostic=True),
        native_agreement_pass=case['native_agreement_pass'],dQ_query_block_scope=blocks,
        represented_fixture_sha256=case['fixture_payload_sha256'],mask_source_derived=True,mask_captured=False,
        policy_unchanged=True,ordinary_deterministic=False,fullpilot_boundary_checks=boundary,
        fullpilot_scope='Same sft.py DDP backward+original synchronization then gradient hash/export before clip/Adam; common six-rank hashes and matched initial/input/reset metadata. No state tensor bytes read.',
        interpretation='Layer33 candidate-warmup same-input complete VJP agrees for None and S1. This rejects simple default-split divergence on this represented case. Its dQ is nonzero only in the final128-query block; earlier layers and different incoming support remain untested. Wholepilot forward loss already differs before Adam; first divergent layer remains unknown.',
        absolute_FP32_qualified=False,full_training_numerically_qualified=False,quality_qualified=False,
        performance_qualified=False,useful_MFU=None,next_GPU_dispatch_allowed=False,
        tensor_payload_or_state_bytes_read=0,framework_imports=0,GPU_calls=0)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--read-closed',action='store_true')
    if parser.parse_args().read_closed:
        value=build()
        with OUT.open('x') as file:json.dump(value,file,indent=2,allow_nan=False);file.write('\n')
        print(json.dumps(dict(path=str(OUT),sha256=digest(OUT),native_agreement=value['native_agreement_pass'],
            full_training_qualified=False)))
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_reads":0}')
