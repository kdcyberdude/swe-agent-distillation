"""Create-only completion metadata from ROOT-earned six cycles/native serving.

Pure CPU JSON only. The original completion_gate still runs at admission;
this helper never reads model/adapter/optimizer/RNG/gradient tensor payloads.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
OUTPUT = LAB / 'reports/actual_prespecified_TRAIN5_six_K6_iterations_complete_v1.json'
INPUTS = {
    'recipe': ('reports/actual_six_group_completion_ROOT_CPU_recipe_v1.json', '83419dfc26131520b6fdfcd05f4f8b5d8a9b7aed0ea89dd4714e5f4dc11d3576'),
    'earned': ('reports/actual_groups1_6_fresh_resume_PRE_final_serving_completion_input_preparation_v3.json', 'e45f1152b4a2f8921d22bf43f1aa5c6a76b91ef7709e24ed50031d9cbb485bc8'),
    'sixth': ('reports/actual_sixth_native_update_export_fresh_resume_v1.json', '43aa5249d6645eccdd7e93b870c47e5570136876dc65eec048f8a68ff22e13ca'),
    'config': ('reports/actual_native_p6_post_export_configuration_snapshot_v1.json', '33e9c47e7d4ab0f2453099fcf2dbae3cf464789a26a50cf4cbc10e8321431b35'),
    'bindings': ('orchestration/actual_final_six_iteration_paired_internal_bindings_v1.json', 'a08057a67cbcdef6e37257051cfb7fdb4bba419517745128bad398f94f62cf9d')}
ARMS = ('unchanged_BASE', 'final_verified_six_iteration_checkpoint')


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path): return json.loads(path.read_text())
def require(ok, message):
    if not ok: raise RuntimeError(message)


def construct():
    data = {}
    for name, (relative, digest) in INPUTS.items():
        path = LAB / relative
        require(sha(path) == digest, 'Exact ROOT-earned metadata required: ' + name)
        data[name] = load(path)
    recipe, earned, sixth, config, bundle = (data[name] for name in INPUTS)
    require(sixth['status'] == 'pass' and sixth['all6_fresh_resume_exact'] is True
        and sixth['campaign_training_iterations_complete'] == sixth['campaign_optimizer_updates_complete'] == 6
        and sixth['fresh_resume_optimizer_steps'] == 0
        and sixth['full_first_original_call_tokens'] == 1566 and sixth['full_first_original_call_actions'] == 264,
        'Actual original sixth all6 full-state zeroStep cycle required')
    require(earned['training_iterations_completed'] == earned['verified_optimizer_updates'] == 6
        and earned['actual_rollouts_captured'] == 36 and len(earned['consumed_prepared_sha256_verified_prefix']) == 6,
        'Six independent prescribed groups and real updates required')
    base, final = (bundle['policy_bindings'][arm] for arm in ARMS)
    require(base['policy']['version'] == 'base' and final['policy'] == {
        name: config['policy_' + name] for name in ('version','alias','checkpoint')}
        and config['policy_version'] == sixth['policy_version'] == 'native-p6'
        and config['policy_checkpoint'] == sixth['adapter_tensor_sha256']
        and config['adapter_directory'] == sixth['export'], 'Exact original BASE and actual P6 serving tuple required')
    require(base['summary'] == final['summary'] and base['native_policy_geometry'] == final['native_policy_geometry']
        and base['acting']['artifact_root'] != final['acting']['artifact_root']
        and set(bundle['native_qualifications']) == set(ARMS), 'Actual disjoint matched native-qualified two-arm bundle required')
    actor_path = Path(final['acting']['artifact_root']) / 'manifest.json'
    require(load(actor_path)['current_head_capture'] == config, 'Final serving manifest must contain the exact actual export config')
    state_path = Path(config['adapter_directory']) / 'training_state.json'
    require(sha(state_path) == config['adapter_files_sha256']['training_state.json'], 'Exact small export state metadata required')
    state = load(state_path)
    require(state['updates_completed'] == 6 and state['adapter_sha256'] == config['policy_checkpoint']
        and state['applied_prepared_sha256'] == earned['consumed_prepared_sha256_verified_prefix'], 'Exact genuine six-update consumed prefix required')
    receipt = copy.deepcopy(earned['future_original_completion_receipt_template'])
    require(receipt['groups'][:5] == recipe['future_original_completion_receipt_template']['groups'][:5]
        and receipt['groups'][5]['optimizer_update_occurred'] is True
        and receipt['groups'][5]['post_iteration_export'] is None
        and receipt['final_resume'] == earned['final_fresh_resume'], 'Original six records/final resume preserved')
    receipt['groups'][5]['post_iteration_export'] = {'path':str(LAB / INPUTS['config'][0]),'sha256':INPUTS['config'][1]}
    receipt.update(status='pass',training_iterations_completed=6,verified_optimizer_updates=6)
    pins = dict(sixth['source_and_raw_proofs'])
    pins.update({str((LAB / relative).relative_to(ROOT)):digest for relative,digest in INPUTS.values()})
    for path in (Path(__file__), actor_path, state_path): pins[str(path.relative_to(ROOT))] = sha(path)
    receipt['source_and_raw_proofs'] = dict(sorted(pins.items()))
    receipt['materialization_scope'] = 'ROOT-earned immutable JSON and source/raw links; original completion_gate required at admission'
    receipt['original_completion_gate_executed_by_materializer'] = False
    receipt['half_elapsed_verified'] = receipt['paired_quality_claim'] = False
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    if not parser.parse_args().execute:
        print(json.dumps({'CPU_dry_only':True,'output':str(OUTPUT),'resource_actions':0,'payload_reads':0}));return
    receipt=construct()
    with OUTPUT.open('x') as stream:json.dump(receipt,stream,indent=2,sort_keys=True);stream.write('\n')
    print(json.dumps({'materialized':{'path':str(OUTPUT),'sha256':sha(OUTPUT)},
        'original_completion_gate_still_required':True,'resource_actions':0,'payload_reads':0}))

if __name__=='__main__':main()
