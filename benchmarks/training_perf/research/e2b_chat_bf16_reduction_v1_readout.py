"""Independent same-geometry one-flag density effect, no inference/writes."""
import argparse
import json
from pathlib import Path

from e2b_actor_density_v1 import UUIDS,sha,comparisons


def detailed(job):
    job=Path(job).resolve();manifest=json.loads((job/'job.json').read_text())
    launch=json.loads((job/'launch.json').read_text());receipt=json.loads((job/'receipt.json').read_text())
    record=json.loads((job/'worker/bf16-reduction-control.json').read_text())
    assert receipt['exit_code']==0 and not receipt['timed_out'] and manifest['source_sha256']==launch['source_sha256']
    for digest in set(manifest['source_sha256'].values()):assert sha(job/'sources'/digest)==digest
    packet_path=Path(receipt['command'][receipt['command'].index('--packet')+1])
    packet=json.loads((job/'sources'/manifest['source_sha256'][str(packet_path)]).read_text())
    assert record['packet_sha256']==manifest['source_sha256'][str(packet_path)]
    assert manifest['gpus']==launch['gpus']==receipt['gpus']==[2] and launch['uuids']==[UUIDS[2]]
    assert record['UUID']==UUIDS[2] and record['physical_gpu']==2 and record['SM']==[8,9]
    assert record['CPU_affinity']==launch['cores'] and len(launch['cores'])==4
    assert record['input_ids']==packet['segment']['input_ids'] and len(record['input_ids'])==542
    assert record['action_mask']==packet['segment']['action_mask']==[False]*92+[True]*450
    assert record['original_body_flags']==packet['original_body_flags']==[False,True,True,True]
    assert record['active_body_flags']==[False,True,True,False] and record['body_flags_restored']
    assert record['original_splitK_flags']==record['active_splitK_flags']==[True,True] and record['splitK_flags_restored']
    assert record['attention_restored'] and record['config_use_cache'] is False and record['gradient_qualification'] is False
    assert record['optimizer_steps']==0 and record['wholecycle_admission'] is False and record['peak_reserved_bytes']<=21*2**30
    assert not record['actor_restarted'] and not record['new_generation'] and not record['default_replayed']
    assert record['selected_head_chunks']==[128,128,128,66]
    calls=record['actual_attention_calls'];assert len(calls)==35
    for index,call in enumerate(calls):
        dim=512 if index%5==4 else 256
        assert call['layer_idx']==index and call['Q_shape']==[1,8,542,dim]
        assert call['K_shape']==call['V_shape']==[1,1,542,dim] and call['mask_shape']==[1,1,542,542]
        assert call['GQA_groups']==8 and call['scale']==1. and call['dropout']==0.
    actual=packet['actor_scores'];default=packet['default_FP32_scores'];scores=record['strict_BF16_scores']
    assert len(actual)==len(default)==len(scores)==450 and packet['density_thresholds']=={'mean':.02,'max':.10}
    candidate_cmp=comparisons(actual,scores);default_cmp=comparisons(actual,default)
    assert candidate_cmp==record['strict_BF16_vs_actor'] and default_cmp==record['retained_default_FP32_vs_actor']==packet['retained_default_comparison']
    assert comparisons(default,scores)==record['strict_BF16_vs_default_FP32']
    coords=[{'action_index':i,'token_position':92+i,'predictor_position':91+i,'token_id':record['input_ids'][92+i],
        'actor':a,'BF16_reduction_disabled':c,'retained_default_FP32':d,
        'controlled_abs_error':abs(a-c),'default_abs_error':abs(a-d)}
        for i,(a,c,d) in enumerate(zip(actual,scores,default))]
    return {'schema':'e2b_actual_chat_bf16_reduction_independent_readout_v1','status':'one_flag_control_assessed',
        'source_sha256':{str(p):sha(p) for p in (job/'job.json',job/'launch.json',job/'receipt.json',job/'worker/bf16-reduction-control.json',Path(__file__).resolve())},
        'source_pins_verified':len(manifest['source_sha256']),'BF16_reduction_disabled_vs_actor':candidate_cmp,
        'retained_default_FP32_vs_actor':default_cmp,'all450_coordinates':coords,
        'effect':{'controlled_outliers':sum(c['controlled_abs_error']>.10 for c in coords),
            'default_outliers':sum(c['default_abs_error']>.10 for c in coords),
            'scores_raw_equal_default':scores==default,
            'mean_abs_error_change':candidate_cmp['mean_abs_logprob_error']-default_cmp['mean_abs_logprob_error'],
            'max_abs_error_change':candidate_cmp['max_abs_logprob_error']-default_cmp['max_abs_logprob_error'],
            'closer_actions':sum(c['controlled_abs_error']<c['default_abs_error'] for c in coords),
            'farther_actions':sum(c['controlled_abs_error']>c['default_abs_error'] for c in coords)},
        'single_base_case_density_passed':candidate_cmp['passed'],'actual_GEMM_algorithm_change_proven':False,
        'cost':{'queue_wall_seconds':receipt['wall_seconds'],'loading_seconds':record['loading_seconds'],
            'worker_seconds':record['worker_seconds'],'scope':'One native-only permission-control diagnostic, no performance comparison'},
        'scope':packet['scope'],'gradient_qualification':False,'adapter_qualification':False,'wholecycle_admission':False}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    job=args.job.resolve();report=detailed(job);source=Path(__file__).resolve()
    code=job/'independent-bf16-reduction-reader';code.mkdir();(code/source.name).write_bytes(source.read_bytes())
    path=job/'independent-bf16-reduction-readout-v1.json'
    with path.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':report['status'],'effect':report['effect'],'output':str(path)}))


if __name__=='__main__':main()
