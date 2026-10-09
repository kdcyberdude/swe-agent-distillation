"""Independent one-case control/candidate effects; stdlib, no new inference."""
import argparse
import json
from pathlib import Path
import time

from e2b_actor_density_v1 import UUIDS,sha,comparisons


def detailed(job):
    job=Path(job).resolve();began=time.monotonic()
    receipt=json.loads((job/'receipt.json').read_text());launch=json.loads((job/'launch.json').read_text())
    manifest=json.loads((job/'job.json').read_text());record=json.loads((job/'worker/native-control.json').read_text())
    assert receipt['exit_code']==0 and not receipt['timed_out'] and manifest['source_sha256']==launch['source_sha256']
    for digest in set(manifest['source_sha256'].values()):assert sha(job/'sources'/digest)==digest
    packet_path=Path(receipt['command'][receipt['command'].index('--packet')+1]);packet=json.loads((job/'sources'/manifest['source_sha256'][str(packet_path)]).read_text())
    assert record['packet_sha256']==manifest['source_sha256'][str(packet_path)]
    assert launch['gpus']==receipt['gpus']==manifest['gpus']==[2] and launch['uuids']==[UUIDS[2]]
    assert record['physical_gpu']==2 and record['UUID']==UUIDS[2] and record['SM']==packet['retained_candidate_SM']==[8,9]
    assert record['CPU_affinity']==launch['cores'] and len(launch['cores'])==4
    assert record['input_ids']==packet['segment']['input_ids'] and len(record['input_ids'])==542
    assert record['action_mask']==packet['segment']['action_mask']==[False]*92+[True]*450
    assert record['original_body_flags']==packet['original_body_flags']==[False,True,True,True] and record['body_flags_restored']
    assert record['FP32_candidate_replayed'] is False and record['actor_restarted'] is False and record['new_generation'] is False
    assert record['optimizer_steps']==0 and record['wholecycle_admission'] is False and record['peak_reserved_bytes']<=21*2**30
    actual=packet['actor_scores'];control=record['control_scores'];candidate=packet['retained_FP32_candidate_scores']
    control_cmp=comparisons(actual,control);candidate_cmp=comparisons(actual,candidate)
    assert control_cmp==record['control_vs_actor'] and candidate_cmp==record['retained_FP32_candidate_vs_actor']==packet['retained_candidate_comparison']
    assert comparisons(control,candidate)==record['control_vs_retained_FP32_candidate']
    assert len(actual)==len(control)==len(candidate)==450 and packet['density_thresholds']=={'mean':.02,'max':.10}
    coordinates=[]
    for i,(a,n,c) in enumerate(zip(actual,control,candidate)):
        en,ec=abs(a-n),abs(a-c)
        if en>.10 or ec>.10:
            coordinates.append({'action_index':i,'token_position':92+i,'predictor_position':91+i,
                'token_id':record['input_ids'][92+i],'actor':a,'native_control':n,'retained_FP32_candidate':c,
                'native_abs_error':en,'candidate_abs_error':ec,'candidate_improves_at_this_coordinate':ec<en})
    native_errors=control_cmp['per_action_absolute_errors'];candidate_errors=candidate_cmp['per_action_absolute_errors']
    movement={'mean_abs_error_change_candidate_minus_native':candidate_cmp['mean_abs_logprob_error']-control_cmp['mean_abs_logprob_error'],
        'max_abs_error_change_candidate_minus_native':candidate_cmp['max_abs_logprob_error']-control_cmp['max_abs_logprob_error'],
        'native_outliers_above_unchanged_max':sum(e>.10 for e in native_errors),
        'candidate_outliers_above_unchanged_max':sum(e>.10 for e in candidate_errors),
        'candidate_closer_actions':sum(c<n for c,n in zip(candidate_errors,native_errors)),
        'candidate_farther_actions':sum(c>n for c,n in zip(candidate_errors,native_errors)),
        'first_native_outlier_action':next((i for i,e in enumerate(native_errors) if e>.10),None),
        'first_candidate_outlier_action':next((i for i,e in enumerate(candidate_errors) if e>.10),None)}
    sources={str(p):sha(p) for p in (job/'job.json',job/'launch.json',job/'receipt.json',job/'worker/native-control.json',Path(__file__).resolve())}
    return {'schema':'e2b_actual_chat_native_control_independent_readout_v1','status':'control_effect_assessed',
        'source_sha256':sources,'source_pins_verified':len(manifest['source_sha256']),
        'native_control_comparison':control_cmp,'retained_FP32_candidate_comparison':candidate_cmp,
        'effect':movement,'all_outlier_coordinates':coordinates,'candidate_replayed':False,'actor_restarted':False,
        'scope':'One retained base chat542IDs/450actions, same nativeV3 body/head flags/checkpoint/basezeroB/seed7/SM89; original attention control versus retained FP32 attention outputs. Adapter remains unscored; no quality/cycle claim.',
        'cost':{'queue_wall_seconds':receipt['wall_seconds'],'loading_seconds':record['loading_seconds'],
            'worker_seconds':record['worker_seconds'],'scope':'One native-only diagnostic pass, no performance comparison'},
        'wholecycle_admission':False,'CPU_seconds':time.monotonic()-began}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    job=args.job.resolve();report=detailed(job);source=Path(__file__).resolve()
    code=job/'independent-control-reader';code.mkdir();(code/source.name).write_bytes(source.read_bytes())
    path=job/'independent-native-control-readout-v1.json'
    with path.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':report['status'],'effect':report['effect'],'output':str(path)}))


if __name__=='__main__':main()
