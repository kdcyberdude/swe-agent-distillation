"""Raw fixed-token density checks only; no model/torch/CUDA imports."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rpc(path):
    raw=json.loads(path.read_text())
    assert hashlib.sha256(raw['response_utf8'].encode()).hexdigest()==raw['response_sha256']
    return json.loads(raw['response_utf8'])['results'][0]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();start=time.monotonic();job=args.job.resolve()
    from e2b_actor_density_v1 import UUIDS,parse_response,comparisons
    from e2b_actor_density_v6 import terminal_witness,validate_head_witness
    worker=job/'worker/fixedtoken-density.json';record=json.loads(worker.read_text())
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    launch=json.loads((job/'launch.json').read_text())
    assert receipt['exit_code']==0 and not receipt['timed_out']
    assert manifest['source_sha256']==launch['source_sha256']
    for digest in set(manifest['source_sha256'].values()):assert sha(job/'sources'/digest)==digest
    assert record['physical_gpu']==2 and record['UUID']==UUIDS[2] and record['SM']==[8,9]
    assert launch['gpus']==receipt['gpus']==manifest['gpus']==[2] and launch['uuids']==[UUIDS[2]]
    assert record['CPU_affinity']==launch['cores'] and len(launch['cores'])==4
    assert record['peak_reserved_bytes']<=22528*2**20 and record['optimizer_steps']==0
    assert record['actor_restarted'] is False and record['new_tokens_generated'] is False
    assert record['body_precision_flags']==[False,True,True,True] and record['precision_flags_restored']
    assert record['attention_override_restored'] and record['wholebody_or_fullcycle_admission'] is False
    packet_path=Path(receipt['command'][receipt['command'].index('--packet')+1]);packet=json.loads(packet_path.read_text())
    assert sha(packet_path)==record['packet_sha256']==manifest['source_sha256'][str(packet_path)]
    assert record['full_checkpoint_sha256']==packet['full_checkpoint_sha256']
    root=Path(__file__).resolve().parents[3]
    previous=root/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v6'
    actor_manifest=json.loads((previous/'job.json').read_text())
    for digest in set(actor_manifest['source_sha256'].values()):assert sha(previous/'sources'/digest)==digest
    raw=json.loads((previous/'worker/base-ordinary_tool-sample.json').read_text())
    assert hashlib.sha256(raw['response_utf8'].encode()).hexdigest()==raw['response_sha256']
    parsed=parse_response(raw['request'],json.loads(raw['response_utf8']))
    assert raw['request']['request_id']==record['source_actor_request_id']==packet['source_actor_request_id']
    ids=raw['request']['prompt']+parsed['generated_token_ids'];mask=[False]*91+[True]*32
    assert ids==packet['segment']['input_ids']==record['input_ids'] and len(ids)==123
    assert mask==packet['segment']['action_mask']==record['action_mask']
    actor=parsed['raw_generated_logprobs'];assert actor==packet['actor_scores']==record['source_actor_scores']
    arm=rpc(previous/'worker/base-ordinary_tool-arm.json')
    terminal=terminal_witness(raw['request'],parsed,rpc(previous/'worker/base-ordinary_tool-sampler.json'),arm)
    actor_packet=json.loads((root/'benchmarks/training_perf/research/e2b_actor_density_v6_packet.json').read_text())
    realized=validate_head_witness(rpc(previous/'worker/realized-head.json'),actor_packet,arm['worker_pid'])
    recomputed={
        'native_vs_actual_actor':comparisons(actor,record['original_native_control_scores']),
        'candidate_vs_actual_actor':comparisons(actor,record['candidate_scores']),
        'candidate_vs_native_diagnostic':comparisons(record['original_native_control_scores'],record['candidate_scores']),
        'native_control_vs_retained_reference':comparisons(packet['retained_native_scores'],record['original_native_control_scores'])}
    for key,value in recomputed.items():assert value==record[key]
    assert record['native_control_reproduces_retained_reference']==(record['original_native_control_scores']==packet['retained_native_scores'])
    calls=record['candidate_attention_call_metadata'];assert [c['layer_idx'] for c in calls]==list(range(35))
    for call in calls:
        dimension=512 if call['layer_idx']%5==4 else 256
        assert call['Q_shape']==[1,8,123,dimension] and call['K_shape']==call['V_shape']==[1,1,123,dimension]
        assert call['head_dim']==dimension and call['GQA_groups']==8 and call['scale']==1. and call['dropout']==0.
        assert call['mask_shape']==[1,1,123,123] and call['mask_dtype'] in ('torch.bfloat16','torch.float32')
        assert call['sliding_window']==(None if dimension==512 else 512)
    passed=recomputed['candidate_vs_actual_actor']['passed'] and recomputed['native_control_vs_retained_reference']['passed']
    assert record['status']==('fixed_case_density_pass' if passed else 'fixed_case_density_fail')
    worst=max(range(32),key=recomputed['candidate_vs_actual_actor']['per_action_absolute_errors'].__getitem__)
    code=job/'independent-reader-code';code.mkdir();source=Path(__file__).resolve();(code/source.name).write_bytes(source.read_bytes())
    report={'schema':'e2b_fixedtoken_attention_density_independent_readout_v1','status':record['status'],
        'source_sha256':{str(p):sha(p) for p in (source,packet_path,job/'job.json',job/'launch.json',job/'receipt.json',worker,
            previous/'worker/base-ordinary_tool-sample.json',previous/'worker/base-ordinary_tool-sampler.json',previous/'worker/realized-head.json')},
        'source_pins_verified':len(manifest['source_sha256']),'original_actor_source_pins_verified':len(actor_manifest['source_sha256']),
        'recomputed_density_metrics':recomputed,'native_repeat_raw_exact_diagnostic':record['native_control_reproduces_retained_reference'],
        'original123IDs_32mask_positions_bound':True,'actual_sampler_terminal':terminal,'realized_actor_FP32_head':realized,
        'all35_new_attention_call_signatures_verified':True,'body_precision_unchanged':True,
        'worst_candidate_action':{'action_index':worst,'predicted_token_position':91+worst,'predictor_position':90+worst,
            'token_id':ids[91+worst],'actor_score':actor[worst],'candidate_score':record['candidate_scores'][worst],
            'abs_error':recomputed['candidate_vs_actual_actor']['per_action_absolute_errors'][worst]},
        'cost':{'queue_wall_seconds':receipt['wall_seconds'],'worker_seconds':record['worker_seconds'],
            'native_loading_seconds':record['native_loading_seconds'],'scope':'Diagnostic single-model load/control/candidate, no speed claim'},
        'thresholds_unchanged':{'mean':.02,'max':.10},'coverage':{'base_ordinary_cases':1,'base_compacted_cases':0,
            'nonzero_adapter_cases':0,'real_chat512_calls':0,'full_K6_cycles':0},
        'next_if_pass':'One bounded actual chat512 native/actor witness on the prospective FP32 attention protocol, plus nonzero adapter resident binding before admitting a realK6 cycle. Do not infer them from this completion32 case.',
        'wholebody_fullcycle_quality_admission':False,'public_GRPO_objective_changed':False,'CPU_seconds':time.monotonic()-start}
    output=job/'independent-fixedtoken-readout-v1.json'
    with output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':report['status'],'candidate':recomputed['candidate_vs_actual_actor'],'output':str(output)}))


if __name__=='__main__':main()
