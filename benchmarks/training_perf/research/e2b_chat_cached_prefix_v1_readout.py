"""Independently bind45 saved cached scores and unchanged failed450 controls."""
import argparse
import json
from pathlib import Path

from e2b_actor_density_v1 import UUIDS,sha,comparisons


def detailed(job):
    job=Path(job).resolve();manifest=json.loads((job/'job.json').read_text())
    launch=json.loads((job/'launch.json').read_text());receipt=json.loads((job/'receipt.json').read_text())
    record=json.loads((job/'worker/cached-prefix.json').read_text())
    assert receipt['exit_code']==0 and not receipt['timed_out'] and manifest['source_sha256']==launch['source_sha256']
    for digest in set(manifest['source_sha256'].values()):assert sha(job/'sources'/digest)==digest
    packet_path=Path(receipt['command'][receipt['command'].index('--packet')+1])
    packet=json.loads((job/'sources'/manifest['source_sha256'][str(packet_path)]).read_text())
    assert record['packet_sha256']==manifest['source_sha256'][str(packet_path)]
    assert manifest['gpus']==launch['gpus']==receipt['gpus']==[2] and launch['uuids']==[UUIDS[2]]
    assert record['UUID']==UUIDS[2] and record['physical_gpu']==2 and record['SM']==[8,9]
    assert record['CPU_affinity']==launch['cores'] and len(launch['cores'])==4
    assert record['input_ids']==packet['segment']['input_ids'] and len(record['input_ids'])==137
    assert record['action_mask']==packet['segment']['action_mask']==[False]*92+[True]*45
    assert record['original_body_flags']==packet['original_body_flags']==[False,True,True,True]
    assert record['body_flags_restored'] and record['attention_restored'] and record['config_use_cache'] is False
    assert record['optimizer_steps']==0 and record['wholecycle_admission'] is False and record['peak_reserved_bytes']<=21*2**30
    assert not record['actor_restarted'] and not record['new_generation'] and not record['monolithic_replayed']
    steps=record['steps'];assert len(steps)==45
    for index,step in enumerate(steps):
        start,end=(0,92) if index==0 else (91+index,92+index)
        assert step['step']==step['target_action_index']==index and step['incoming_cache_position']==start
        assert step['input_ids']==record['input_ids'][start:end] and step['position_ids']==list(range(start,end))
        assert step['returned_cache_length']==end and step['actual_attention_calls']==35
        assert step['shared_source_layers']=={'full_attention':14,'sliding_attention':13} and len(step['cache_shapes'])==15
        assert step['cache_shapes']==[[1,1,end,512 if layer%5==4 else 256] for layer in range(15)]
    assert steps[-1]['incoming_cache_position']==135 and steps[-1]['returned_cache_length']==136
    scores=record['cached_scores'];actual=packet['actor_scores'];candidate=packet['monolithic_FP32_scores'];native=packet['monolithic_native_scores']
    assert len(scores)==len(actual)==len(candidate)==len(native)==45 and packet['unchanged_density_thresholds']=={'mean':.02,'max':.10}
    cached_cmp=comparisons(actual,scores);candidate_cmp=comparisons(actual,candidate);native_cmp=comparisons(actual,native)
    assert cached_cmp==record['cached_vs_actor'] and candidate_cmp==record['retained_monolithic_FP32_vs_actor']
    assert native_cmp==record['retained_monolithic_native_vs_actor'] and comparisons(candidate,scores)==record['cached_vs_monolithic_FP32']
    coords=[{'action_index':i,'token_position':92+i,'predictor_position':91+i,'token_id':record['input_ids'][92+i],
        'actor':a,'cached_FP32':c,'monolithic_FP32':m,'monolithic_native':n,
        'cached_abs_error':abs(a-c),'monolithic_FP32_abs_error':abs(a-m),'monolithic_native_abs_error':abs(a-n)}
        for i,(a,c,m,n) in enumerate(zip(actual,scores,candidate,native))]
    return {'schema':'e2b_actual_chat_cached_prefix_independent_readout_v1','status':'cached_prefix_assessed',
        'source_sha256':{str(p):sha(p) for p in (job/'job.json',job/'launch.json',job/'receipt.json',job/'worker/cached-prefix.json',Path(__file__).resolve())},
        'source_pins_verified':len(manifest['source_sha256']),'cached_vs_actor':cached_cmp,
        'retained_monolithic_FP32_vs_actor':candidate_cmp,'retained_monolithic_native_vs_actor':native_cmp,
        'all45_coordinates':coords,'whole450_failure_unchanged':packet['whole450_failure'],
        'coverage':{'prompt_tokens':92,'selected_actions':45,'body_calls':45,'saved1token_steps':44,'actual_attention_calls':1575,
            'final_input_position':135,'final_target_position':136,'cache_eviction_tested':False},
        'cost':{'queue_wall_seconds':receipt['wall_seconds'],'loading_seconds':record['loading_seconds'],
            'worker_seconds':record['worker_seconds'],'scope':'Single native-only cached attribution; no performance comparison'},
        'scope':packet['contract_limits'],'wholecycle_admission':False}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    job=args.job.resolve();report=detailed(job);source=Path(__file__).resolve()
    code=job/'independent-cached-prefix-reader';code.mkdir();(code/source.name).write_bytes(source.read_bytes())
    path=job/'independent-cached-prefix-readout-v1.json'
    with path.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':report['status'],'cached_vs_actor':report['cached_vs_actor'],'output':str(path)}))


if __name__=='__main__':main()
