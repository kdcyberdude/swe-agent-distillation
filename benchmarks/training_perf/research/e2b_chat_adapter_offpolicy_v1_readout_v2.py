"""Pure composition of original raw chat witnesses and new adapter511 scores."""
import argparse
import hashlib
import json
from pathlib import Path

from e2b_actor_density_v1 import sha
from e2b_chat_fp32_attention_v3_readout import detailed as original_actual
from e2b_chat_adapter_offpolicy_v1_readout import detailed as adapter_actual


def detailed(job):
    job = Path(job).resolve(); result = adapter_actual(job)
    if result['status'] != 'saved_adapter_behavior_evidence_complete': return result
    manifest = json.loads((job/'job.json').read_text()); receipt = json.loads((job/'receipt.json').read_text())
    packet_path = Path(receipt['command'][receipt['command'].index('--packet')+1])
    packet = json.loads((job/'sources'/manifest['source_sha256'][str(packet_path)]).read_text())
    bindings = packet['behavior_source_bindings']; original = Path(bindings['original_job'])
    proof = original_actual(original)
    original_manifest = json.loads((original/'job.json').read_text())
    original_receipt = json.loads((original/'receipt.json').read_text())
    original_packet_path = Path(original_receipt['command'][original_receipt['command'].index('--packet')+1])
    original_packet = json.loads((original/'sources'/original_manifest['source_sha256'][str(original_packet_path)]).read_text())
    original_cases = json.loads((original/'worker/actual-chat-cases.json').read_text())
    assert packet['case'] == original_cases[1]
    assert packet['checkpoint_identity'] == original_packet['original_packet']['actor']['checkpoint_identity']
    assert packet['full_checkpoint_sha256'] == original_packet['full_checkpoint_sha256']
    assert packet['adapter'] == original_packet['original_packet']['adapter']
    assert proof['status'] == bindings['old_density_status'] == 'two_chat_density_rejected'
    assert proof['coverage']['actual_chat_calls'] == 2 and proof['coverage']['scored_calls'] == 1
    assert all(proof[k] for k in ('all_actions_captured','engine_terminal_verified','resident_adapter_verified',
        'owned_cleanup_verified','realized_FP32_head')) and not proof['native_density_passed']
    assert proof['arithmetic_mode'] == result['arithmetic_mode'] == packet['arithmetic_mode']
    assert proof['actor_recipe_sha256'] == bindings['actor_recipe_sha256']
    assert proof['adapter_sha256'] == bindings['serving_adapter_sha256']
    assert packet['adapter']['source_full_adapters_sha256'] == proof['adapter_export_source_sha256']
    assert proof['qualified_graphics_session'] == bindings['qualified_graphics_session']
    assert [row['mode'] for row in proof['observations']] == ['base','adapter']
    assert [(row['prompt_tokens'],row['generated_tokens']) for row in proof['observations']] == [(92,450),(113,511)]
    base = result['retained_base_comparison']; adapter = result['actual_adapter_comparison']
    assert proof['recomputed_density'][0]['comparison'] == base
    assert packet['case']['request_id'] == proof['observations'][1]['request_id']
    evidence = {**proof['evidence_sha256'], **result['source_sha256']}
    readers = [Path(__file__).resolve(), Path(__file__).with_name('e2b_chat_adapter_offpolicy_v1_readout.py'),
        Path(__file__).with_name('e2b_chat_fp32_attention_v3_readout.py')]
    reader_pins = {str(p):sha(p) for p in readers}
    assert all(manifest['source_sha256'][str(p)] == reader_pins[str(p)] for p in readers[1:])
    limits = {'mean_abs_logprob_error':.02,'max_abs_logprob_error':.10}
    maximum_delta = max(abs(x-y) for row in (base,adapter) for x,y in
        zip(row['actor_raw_logprobs'],row['native_teacher_forced_logprobs']))
    masks = {'base':{'prompt_tokens':92,'actions':450,'source':'original raw chat + base native.json'},
        'adapter':{'prompt_tokens':113,'actions':511,'input_ids_sha256':hashlib.sha256(
            json.dumps(packet['case']['segment']['input_ids'],separators=(',',':')).encode()).hexdigest(),
            'source':'original raw chat + byte-verified new native adapter scorer'}}
    return {**result,'schema':'e2b_saved_two_case_offpolicy_independent_readout_v2',
        'status':'saved_two_case_behavior_mechanics_valid', 'reader_source_sha256':reader_pins,
        'raw_capture_proof':{'job':str(original),'receipt_sha256':sha(original/'receipt.json'),
            'report_path':str(original/'independent-chat-density-readout-v3.json'),
            'report_sha256':sha(original/'independent-chat-density-readout-v3.json'),
            'source_sha256':proof['source_sha256'],'evidence_sha256':proof['evidence_sha256']},
        'observations':proof['observations'], 'all_actions_captured':True,'engine_terminal_verified':True,
        'resident_adapter_verified':True,'owned_cleanup_verified':True,
        'realized_FP32_head':proof['realized_FP32_head'],'actor_recipe':proof['actor_recipe'],
        'actor_recipe_sha256':proof['actor_recipe_sha256'],'adapter_sha256':proof['adapter_sha256'],
        'adapter_export_source_sha256':proof['adapter_export_source_sha256'],
        'checkpoint_identity':packet['checkpoint_identity'],'full_checkpoint_sha256':packet['full_checkpoint_sha256'],
        'native_full_adapter_source':packet['adapter']['source_full_adapters'],
        'native_full_adapter_sha256':packet['adapter']['source_full_adapters_sha256'],
        'qualified_graphics_session':proof['qualified_graphics_session'],
        'graphics_session_event_count':proof['graphics_session_event_count'],
        'runtime_source_sha256':{**proof['runtime_source_sha256'],**manifest['source_sha256']},
        'evidence_sha256':evidence,'request_max_tokens':512,'coverage':{'actual_actor_calls':2,
            'actor_action_tokens':961,'native_action_tokens':961,'new_native_action_tokens':511,'reused_native_action_tokens':450},
        'behavior_mask_contract':{'masked':'all actual prompt/tool/summary tokens','selected':'every actual returned action',
            'score_position':'input token position minus1','cases':masks},
        'normalizations':{'actor':'source-verified neutral full-vocabulary raw FP32 log-softmax at actual sampler',
            'learner':'nativeV3 FP32 head/softcap/stable selected log-probabilities, unchanged default BF16 body and FP32 attention, chunks128',
            'GRPO_group_advantage_or_loss_weighting_applied':False},
        'all_numerical_scores_finite':True,'body_flags_and_attention_geometry_restored':True,
        'max_abs_logratio':maximum_delta,'no_logratio_clamp_saturation':maximum_delta<20,
        'raw_correspondence_thresholds':limits,'raw_base_correspondence_pass':base['passed'],
        'raw_adapter_correspondence_pass':adapter['passed'],'raw_both_correspondence_pass':False,
        'original_two_chat_density_status':'FAILED_UNCHANGED','old_two_chat_density_pass':False,
        'prospective_optimization_contract':'prospective_actual_q_clipped_token_surrogate_v1',
        'offpolicy_runtime_admitted':False,'wholecycle_admission':False,'gradient_qualification':False,
        'training_quality':'UNMEASURED','original_capture_cost':proof['cost']}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--job',type=Path,required=True)
    args = parser.parse_args(); job = args.job.resolve(); result = detailed(job)
    with (job/'independent-adapter-offpolicy-readout-v2.json').open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False); stream.write('\n')
    print(json.dumps({'status':result['status'],'output':str(job/'independent-adapter-offpolicy-readout-v2.json')}))


if __name__ == '__main__': main()
