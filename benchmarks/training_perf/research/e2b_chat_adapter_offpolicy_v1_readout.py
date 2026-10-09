"""Pure saved-adapter511 readout; failed correspondence never becomes admission."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from e2b_actor_density_v1 import UUIDS, sha, comparisons


def adapter_fingerprints(path):
    data = Path(path).read_bytes(); size = int.from_bytes(data[:8], 'little')
    header = json.loads(data[8:8+size]); result = {}
    for key, row in header.items():
        if key == '__metadata__': continue
        name = key.removeprefix('module.'); lo, hi = row['data_offsets']
        assert name not in result and row['dtype'] == 'BF16'
        result[name] = {'shape': row['shape'], 'dtype': 'torch.bfloat16',
            'sha256': hashlib.sha256(data[8+size+lo:8+size+hi]).hexdigest()}
    assert len(result) == 100
    return result


def ratios(actual, current):
    delta = [p-q for q,p in zip(actual,current)]; weights = [math.exp(x) for x in delta]
    ordered = sorted(weights); n = len(weights)
    return {'min': min(weights), 'median': ordered[n//2], 'p95': ordered[int((n-1)*.95)],
        'max': max(weights), 'below_.8': sum(x<.8 for x in weights),
        'above_1.2': sum(x>1.2 for x in weights), 'sum_logratios': math.fsum(delta),
        'sampled_token_weight_ESS_heuristic': math.fsum(weights)**2/math.fsum(x*x for x in weights),
        'per_action_ratios': weights,
        'scope': 'Conditional p/q at q-sampled prefixes. ESS is descriptive, not an independent-sample or full-support proof; sum_logratios is one-call trajectory diagnostic, not a training weight.'}


def detailed(job):
    job = Path(job).resolve(); manifest = json.loads((job/'job.json').read_text())
    launch = json.loads((job/'launch.json').read_text()); receipt = json.loads((job/'receipt.json').read_text())
    assert manifest['source_sha256'] == launch['source_sha256']
    for digest in set(manifest['source_sha256'].values()): assert sha(job/'sources'/digest) == digest
    packet_path = Path(receipt['command'][receipt['command'].index('--packet')+1])
    packet = json.loads((job/'sources'/manifest['source_sha256'][str(packet_path)]).read_text())
    assert manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [2] and launch['uuids'] == [UUIDS[2]]
    path = job/'worker/adapter-offpolicy.json'
    record = json.loads(path.read_text()) if path.exists() else None
    sources = {str(p): sha(p) for p in (job/'job.json',job/'launch.json',job/'receipt.json',Path(__file__).resolve())}
    if record is not None: sources[str(path)] = sha(path)
    if receipt['exit_code'] != 0 or receipt['timed_out'] or not record or record['status'] != 'adapter_behavior_evidence_complete':
        return {'schema': 'e2b_saved_adapter_offpolicy_independent_readout_v1',
            'status': 'adapter_behavior_evidence_incomplete', 'source_sha256': sources,
            'retained_prefix': record, 'old_two_chat_density_pass': False, 'wholecycle_admission': False}
    assert record['packet_sha256'] == manifest['source_sha256'][str(packet_path)]
    assert record['UUID'] == UUIDS[2] and record['physical_gpu'] == 2 and record['SM'] == [8,9]
    assert record['CPU_affinity'] == launch['cores'] and len(launch['cores']) == 4
    case = packet['case']; base = packet['retained_base_comparison']
    assert record['input_ids'] == case['segment']['input_ids'] and len(record['input_ids']) == 624
    assert record['action_mask'] == case['segment']['action_mask'] == [False]*113+[True]*511
    assert case['segment']['old_logprobs'] == [None]*113+case['actor_scores']
    assert record['request_id'] == case['request_id'] and case['mode'] == 'adapter'
    assert record['original_body_flags'] == packet['original_body_flags'] == [False,True,True,True]
    assert record['body_flags_restored'] and record['attention_restored'] and record['config_use_cache'] is False
    assert record['selected_head_chunks'] == [128,128,128,127] and record['peak_reserved_bytes'] <= 21*2**30
    assert not any(record[k] for k in ('retained_base_replayed','actor_restarted','new_generation','optimizer_steps',
        'wholecycle_admission','old_two_chat_density_pass','gradient_qualification'))
    assert record['arithmetic_mode'] == packet['arithmetic_mode']
    assert record['native_adapter_source_sha256'] == packet['adapter']['source_full_adapters_sha256']
    adapter_path = Path(packet['adapter']['source_full_adapters'])
    assert manifest['source_sha256'][str(adapter_path)] == packet['adapter']['source_full_adapters_sha256']
    archived_adapter = job/'sources'/manifest['source_sha256'][str(adapter_path)]
    assert record['native_adapter_tensor_fingerprints'] == adapter_fingerprints(archived_adapter)
    assert record['actual_nonzero_B_elements'] == packet['adapter']['export']['nonzero_B_elements'] > 0
    calls = record['actual_attention_calls']; assert len(calls) == 35
    for index, call in enumerate(calls):
        dim = 512 if index%5 == 4 else 256
        assert call['layer_idx'] == index and call['Q_shape'] == [1,8,624,dim]
        assert call['K_shape'] == call['V_shape'] == [1,1,624,dim] and call['mask_shape'] == [1,1,624,624]
        assert call['GQA_groups'] == 8 and call['scale'] == 1. and call['dropout'] == 0.
    comparison = comparisons(case['actor_scores'], record['adapter_scores'])
    assert len(record['adapter_scores']) == len(case['actor_scores']) == 511 and comparison == record['comparison']
    assert record['retained_base_comparison'] == base and not base['passed']
    assert packet['density_thresholds'] == {'mean':.02,'max':.10}
    base_cmp = comparisons(base['actor_raw_logprobs'],base['native_teacher_forced_logprobs'])
    assert base_cmp == base and len(base_cmp['actor_raw_logprobs']) == 450
    coordinates = [{'action_index':i,'token_position':113+i,'predictor_position':112+i,
        'token_id':record['input_ids'][113+i],'actor':a,'native':n,'signed_logratio':n-a,'abs_error':abs(n-a)}
        for i,(a,n) in enumerate(zip(case['actor_scores'],record['adapter_scores']))]
    return {'schema':'e2b_saved_adapter_offpolicy_independent_readout_v1',
        'status':'saved_adapter_behavior_evidence_complete', 'source_sha256':sources,
        'source_pins_verified':len(manifest['source_sha256']), 'arithmetic_mode':record['arithmetic_mode'],
        'retained_base_comparison':base_cmp, 'actual_adapter_comparison':comparison,
        'base_ratios':ratios(base_cmp['actor_raw_logprobs'],base_cmp['native_teacher_forced_logprobs']),
        'adapter_ratios':ratios(case['actor_scores'],record['adapter_scores']), 'all511_coordinates':coordinates,
        'adapter_outliers_above_unchanged_max':sum(c['abs_error']>.10 for c in coordinates),
        'old_two_chat_density_pass':False, 'thresholds_unchanged':packet['density_thresholds'],
        'actual_native_adapter_bytes_match_full_export':True, 'behavior_source_bindings':packet['behavior_source_bindings'],
        'actor_scores_replaced':False, 'base_replayed':False, 'optimizer_steps':0,
        'gradient_qualification':False, 'wholecycle_admission':False, 'training_quality':'UNMEASURED',
        'cost':{'queue_wall_seconds':receipt['wall_seconds'],'worker_seconds':record['worker_seconds'],
            'loading_seconds':record['loading_seconds'],'scope':'One native adapter diagnostic; old actor/base cost remains in original receipts.'}}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--job',type=Path,required=True)
    args = parser.parse_args(); job = args.job.resolve(); result = detailed(job)
    with (job/'independent-adapter-offpolicy-readout-v1.json').open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False); stream.write('\n')
    print(json.dumps({'status':result['status'],'output':str(job/'independent-adapter-offpolicy-readout-v1.json')}))


if __name__ == '__main__': main()
