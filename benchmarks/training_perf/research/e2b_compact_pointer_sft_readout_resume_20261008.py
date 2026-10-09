"""Default-off stdlib readout for the composed pointer/compact six-update pair.

Each new arm must exactly reproduce its corresponding retained six-update arm.
Exact state permits evidence reuse, never automatic promotion or strict-gate repair.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import e2b_pointer_product_sft_readout_resume_20261008 as base
stats = base.stats
require, near, argument, archived = base.require, base.near, base.argument, base.archived
tensor_file, expected_adapters = base.tensor_file, base.expected_adapters
BASE_SHA = '0576eda71a41ee998f17657b6b238b06bdafc78a42e49207657e12de1b8283ac'
PLAN_SHA = '37450621ad07ebad2e23d276e26ede9f419257a432514bbc12855c0a1580ac91'
ENTRY = str(HERE / 'e2b_compact_pointer_sft_resume_20261008.py')
ENTRY_SHA = '4b360b8bffd638d99d19835e2ecc0d9c40961a712d2c6907957a6d7da4824a01'
SFT_SHA = base.SFT_SHA
PROTOCOL = {'measured_updates': 6, 'warmup_batch_index': 0,
    'measured_batch_indices': list(range(6)), 'global_input_tokens': 274440,
    'global_target_tokens': 4679, 'reset_state_between_measured_batches': False}
IDENTITY = base.IDENTITY
TRAJECTORY = ('global_loss_contribution', 'gradient_sha256', 'adapter_grad_norm',
    'nonzero_lora_a_gradient_count', 'optimizer_step', 'input_tokens', 'target_tokens',
    'batch_index', 'batch_sha256', 'useful_model_training_flops_estimate')



def equal_files(old, new):
    value = base.equal_files(old, new)
    return {'reference_sha256': value['selected_sha256'], 'new_sha256': value['pointer_sha256'],
            'bytes': value['bytes'], 'bytes_equal': value['bytes_equal']}

def validate_receipt(item):
    job, launch, receipt = [item[k] for k in ('job', 'launch', 'receipt')]
    require(item['result'] is not None and receipt['exit_code'] == 0
            and receipt['reason'] == 'completed' and receipt['timed_out'] is False
            and not receipt.get('resource_violation'), 'Incomplete or resource-failed job')
    require(receipt['label'] == job['label'] == item['path'].name
            and receipt['gpus'] == launch['gpus'] == job['gpus'] == list(range(6))
            and job['diagnostic_timing'] is False
            and 0 < receipt['wall_seconds'] <= job['timeout_seconds'], 'Receipt scope differs')
    require(launch['source_sha256'] == job['source_sha256'], 'Launched source closure differs')
    executed = [s.replace('{output}', str(item['path'] / 'worker')) for s in job['command']]
    require(launch['command'] == receipt['command'] == executed, 'Actual executed argv differs')
    require(len(launch['cores']) == job['cpu_threads'] and len(set(launch['cores'])) == len(launch['cores'])
            and launch['environment']['CUDA_VISIBLE_DEVICES'].split(',') == launch['uuids']
            and launch['uuids'] == item['result']['uuids'], 'Actual CPU/GPU allocation differs')


def original_arguments(item, plan):
    return [str(item['path'] / 'worker') if x == '{output}' else x for x in plan['sft_arguments']]


def verify_training(item, plan):
    result = item['result']; original = original_arguments(item, plan)
    require(argument(original, 'repeats') == '6' and '--trajectory' in original
            and '--export-adapters' in original, 'Original six-update argv differs')
    for flag in ('model', 'attention', 'softmax', 'activation-storage', 'assignment', 'checkpoint-cache'):
        require(result[flag.replace('-', '_')] == argument(original, flag), 'Result/argv differs: ' + flag)
    require(result['model'] == 'e2b' and result['precision'] == 'BF16' and result['world_size'] == 6
            and result['lora_rank'] == 32 and result['lora_alpha'] == 64
            and result['trajectory'] and result['full_adapter_export']
            and not result['diagnostic_timing'] and result['campaign_mutations'] == 0
            and result['source_sha256'] == SFT_SHA and result['assignment'] == 'original'
            and result['example_order'] == list(range(6)), 'Original model/math/timing scope changed')
    require(result['softmax'] == 'window_pointer_av_4090' and result['checkpoint_cache'] == 'mlp_window_capacity'
            and result['attention'] == 'eager' and result['activation_storage'] == 'gpu'
            and result['profiled_repetition'] is None,
            'Original selected attention/cache or diagnostic scope changed')
    fixture, input_sha = archived(item, argument(original, 'inputs'))
    require(result['inputs_sha256'] == input_sha and fixture['format'] == 'sft_varying_batches_v1'
            and len(fixture['batches']) == 6, 'Frozen varying input fixture differs')
    config, config_sha = archived(item, str(ROOT / 'models/gemma-4-E2B-it/config.json'))
    require(result['model_config_sha256'] == config_sha, 'Model config pin differs')
    expected = expected_adapters(config['text_config'])
    require([r['rank'] for r in result['per_rank']] == list(range(6))
            and len(result['aggregate']) == 6, 'Result rank/update coverage differs')
    rows = [rank['rows'] for rank in result['per_rank']]
    batch_sha = [hashlib.sha256(json.dumps(b, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                 for b in fixture['batches']]
    scope = result['measurement_scope']
    require(scope['batch_sha256'] == batch_sha and scope['measured_batch_indices'] == list(range(6))
            and scope['warmup_batch_index'] == 0
            and scope['state_protocol'] == 'separate first-batch warmup, restore initial adapters/AdamW before update1, then continuous AdamW',
            'Warmup/reset/changing-batch scope changed')
    for rank, rank_rows in enumerate(rows):
        require(len(rank_rows) == 7 and result['per_rank'][rank]['parameter_names'] == list(expected),
                'All seven rows/all100 original LoRA names required')
        for index, row in enumerate(rank_rows):
            batch_index = max(0, index - 1); batch = fixture['batches'][batch_index]
            example = batch['examples'][rank]
            require(row['repetition'] == index and row['warmup'] == (index == 0)
                    and not row['profiled'] and row['optimizer_step'] == max(1, index)
                    and row['batch_index'] == batch_index and row['batch_sha256'] == batch_sha[batch_index]
                    and row['input_tokens'] == len(example['input_ids'])
                    and row['target_tokens'] == example['target_tokens']
                    and row['global_input_tokens'] == batch['global_input_tokens']
                    and row['global_target_tokens'] == batch['global_target_tokens'],
                    'Rank input/objective/optimizer schedule differs')
            require(math.isfinite(row['global_loss_contribution'])
                    and math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm'] > 0
                    and re.fullmatch('[0-9a-f]{64}', row['gradient_sha256'])
                    and all(math.isfinite(row[k]) and row[k] >= 0 for k in
                        ('forward_seconds', 'backward_seconds', 'gradient_validation_clip_seconds',
                         'optimizer_seconds', 'final_sync_wait_seconds', 'step_seconds')),
                    'Nonfinite training loss/gradient/timing')
    for index, aggregate in enumerate(result['aggregate']):
        batch = fixture['batches'][index]
        require(len(batch['examples']) == 6 and batch['global_input_tokens'] == sum(len(e['input_ids']) for e in batch['examples'])
                and batch['global_target_tokens'] == sum(e['target_tokens'] for e in batch['examples'])
                and all(len(e['input_ids']) - e['loss_start'] == e['target_tokens'] for e in batch['examples']),
                'Original global supervised-token denominator differs')
        require(aggregate['repetition'] == index + 1 and aggregate['batch_index'] == index
                and aggregate['batch_sha256'] == batch_sha[index]
                and aggregate['input_tokens'] == batch['global_input_tokens']
                and aggregate['target_tokens'] == batch['global_target_tokens'], 'Aggregate input schedule differs')
        near(aggregate['loss'], math.fsum(r[index + 1]['global_loss_contribution'] for r in rows),
             'Aggregate loss is not all-rank supervised-token sum')
        near(aggregate['step_seconds'], max(r[index + 1]['step_seconds'] for r in rows), 'Aggregate step not rank-max')
    loop = result['measured_loop']; raw = [r['measured_loop_energy'] for r in result['per_rank']]
    seconds = max(r['seconds'] for r in raw); joules = []
    for rank, interval in enumerate(raw):
        require(interval['method'] == 'NVML cumulative GPU board energy'
                and set(interval['per_gpu_joules']) == {plan['uuids'][rank]}, 'Board-energy identity changed')
        value = interval['per_gpu_joules'][plan['uuids'][rank]]
        require(value is not None and math.isfinite(value) and value > 0, 'Missing/nonfinite raw board energy')
        near(interval['joules'], value, 'Raw board-energy sum differs');joules.append(value)
    require(loop['updates'] == 6 and seconds > 0 and loop['input_tokens'] == 274440
            and loop['target_tokens'] == 4679, 'Loop coverage differs')
    near(loop['seconds'], seconds, 'Loop is not raw rank-max interval')
    near(loop['joules'], math.fsum(joules), 'Loop is not raw six-board energy sum')
    near(loop['input_tokens_per_second'], 274440 / seconds, 'Input token rate differs')
    near(loop['target_tokens_per_second'], 4679 / seconds, 'Target token rate differs')
    work = sum(row['useful_model_training_flops_estimate'] for rank_rows in rows for row in rank_rows[1:])
    require(loop['useful_model_training_flops_estimate_total'] == work
            == sum(r['useful_model_training_flops_estimate'] for r in result['aggregate']), 'Useful arithmetic ledger differs')
    near(loop['mean_update_seconds'], seconds / 6, 'Mean update duration differs')
    near(loop['estimated_useful_tflops'], work / seconds / 1e12, 'Useful FLOP rate differs')
    near(loop['estimated_mfu_pct_of_nominal_dense_bf16'], work / seconds / (1124.1e12) * 100, 'Useful nominal MFU differs')
    require(work == 2530043430322176, 'Frozen six-update useful FLOP ledger changed')
    return expected, rows, config['text_config']['layer_types'].count('sliding_attention')


def verify_compact(witnesses, arm, digest, original, rows, layers):
    require([w['rank'] for w in witnesses] == list(range(6)), 'Compact rank coverage differs')
    for rank, w in enumerate(witnesses):
        active = arm == 'compact' and rank in (2, 3, 4)
        require(w['arm'] == arm and w['completed'] is True and w['plan_sha256'] == digest
                and w['actual_original_SFT_argv'] == original
                and w['backward_calls'] == (layers * 7 if active else 0), 'Compact execution coverage differs')
        lengths = {r['input_tokens'] for r in rows[rank]}
        wanted = {(t, (256,2048,1), (2048,256,1)) for t in lengths} if active else set()
        require(all(len(v['query_stride']) == len(v['incoming_stride']) == 4 for v in w['live_layouts']),
                'Compact rank-four strides required')
        actual = {(v['tokens'],tuple(v['query_stride'][1:]),tuple(v['incoming_stride'][1:])) for v in w['live_layouts']}
        require(actual == wanted and (not active or all(7168 < t <= 8192 for t in lengths)),
                'Compact live lengths/strides differ')


def new_admission(item, arm, prespec):
    validate_receipt(item)
    manifest = stats.read(Path(prespec['manifests'][arm]['path']))
    require(stats.sha(Path(prespec['manifests'][arm]['path'])) == prespec['manifests'][arm]['sha256'],
            'Frozen actual v3 manifest changed')
    require(all(item['job'][k] == v for k,v in manifest.items()), 'Actual job differs from v3 manifest')
    command = item['job']['command']; planpath = argument(command, 'plan')
    require(command == [str(ROOT / 'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6',
        '--',ENTRY,'--run','--plan',planpath,'--arm',arm,'--output','{output}'], 'Actual v3 argv differs')
    plan,digest = archived(item,planpath)
    require(digest == PLAN_SHA and plan['dispatch_admitted'] is True
            and plan['protocol'] == PROTOCOL, 'Frozen admitted plan/protocol differs')
    require(item['job']['source_sha256'][ENTRY] == ENTRY_SHA
            and item['job']['source_sha256'][plan['sft_worker']] == SFT_SHA
            and all(item['job']['source_sha256'][n] == h for n,h in plan['source_sha256'].items()),
            'Original SFT/composition source closure differs')
    require(item['launch']['uuids'] == plan['uuids'] and len(set(plan['uuids'])) == 6,
            'Actual ordered six GPU identities differ')
    expected,rows,layers = verify_training(item,plan)
    original = original_arguments(item,plan)
    require('--quality-inputs' not in original and item['quality'] is None
            and 'heldout_quality' not in item['result'], 'New pair must not repeat quality')
    pointer = [stats.read(item['path']/f'worker/pointer-product-runtime-rank{r}.json') for r in range(6)]
    # Pointer witness text describing dense backward is inherited; compact patch
    # source and its own witness below are authoritative for the compact arm.
    for rank,w in enumerate(pointer):
        active = rank in (2,3,4)
        require(w['rank'] == rank and w['arm'] == 'pointer' and w['completed'] is True
                and w['plan_sha256'] == digest and w['actual_original_SFT_argv'] == original
                and (w['QK_calls'],w['dP_calls']) == ((layers*14,layers*7) if active else (0,0)),
                'Pointer execution coverage differs')
        wanted = {(op,t,(256,2048,1)) for op in ('QK','dP') for t in {x['input_tokens'] for x in rows[rank]}} if active else set()
        require({(v['operation'],v['tokens'],tuple(v['operand_stride'])) for v in w['live_layouts']} == wanted,
                'Pointer live lengths/strides differ')
    compact = [stats.read(item['path']/f'worker/compact-runtime-rank{r}.json') for r in range(6)]
    verify_compact(compact,arm,digest,original,rows,layers)
    composed = [stats.read(item['path']/f'worker/compact-pointer-runtime-rank{r}.json') for r in range(6)]
    for rank,w in enumerate(composed):
        require(w['schema'] == 'e2b_compact_pointer_composition_runtime_v1' and w['rank'] == rank
                and w['arm'] == arm and w['completed'] is True and w['plan_sha256'] == digest
                and w['entry_source_sha256'] == ENTRY_SHA and w['original_SFT_delegations'] == 1
                and w['original_SFT_source_forks'] == 0 and w['pointer_products_enabled_in_both_arms'] is True
                and w['compact_backward_enabled'] == (arm == 'compact')
                and w['automatic_promotion'] is False, 'Composed delegation witness differs')
    return plan,expected,{'pointer':pointer,'compact':compact,'composition':composed}


def old_admission(item, arm, new_plan):
    validate_receipt(item)
    require(str(item['path']) == new_plan['reference_jobs'][arm], 'Wrong respective old six-update reference')
    resultpath = str(item['path']/'worker/result.json')
    require(stats.sha(Path(resultpath)) == new_plan['source_sha256'][resultpath], 'Old result identity changed')
    command = item['job']['command']; planpath = argument(command,'plan')
    plan,digest = archived(item,planpath)
    require(plan['dispatch_admitted'] is True and argument(command,'arm') == arm
            and str(HERE/'e2b_compact_sft_resume_20261008.py') in command
            and item['job']['source_sha256'] == {**plan['source_sha256'],planpath:digest}
            and plan['protocol'] == PROTOCOL, 'Old reference dispatch/source/protocol differs')
    for name,d in plan['source_sha256'].items():
        if name in new_plan['source_sha256']:
            require(new_plan['source_sha256'][name] == d, 'Old/new shared source pin differs: '+name)
    require(item['launch']['uuids'] == plan['uuids'] == new_plan['uuids'], 'Old device identities differ')
    expected,rows,layers = verify_training(item,plan)
    original=original_arguments(item,plan)
    require(argument(original,'quality-inputs-sha256') == '0a1e3ca8ed0cf056c3a24fa1baeef7e36025ffb4c15977f548f969da6a47cd49'
            and item['quality'] is not None and item['quality'] == item['result']['heldout_quality']
            and set(item['quality']) == {'initial','update6'}, 'Old native quality binding differs')
    witnesses=[stats.read(item['path']/f'worker/compact-runtime-rank{r}.json') for r in range(6)]
    verify_compact(witnesses,arm,digest,original,rows,layers)
    return plan,expected,witnesses


def training_argv(arguments):
    result=list(arguments)
    for flag in ('output','quality-inputs','quality-inputs-sha256'):
        marker='--'+flag
        if marker in result:
            require(result.count(marker)==1, 'Duplicate reference argument')
            i=result.index(marker);del result[i:i+2]
    return result


def compare_identity(left,right):
    for key in IDENTITY:
        require(left['result'][key] == right['result'][key], 'Model/math/runtime identity differs: '+key)
    a=[r['initial_adapter_sha256'] for r in left['result']['per_rank']]
    b=[r['initial_adapter_sha256'] for r in right['result']['per_rank']]
    require(a == b and len(set(a)) == 1 and re.fullmatch('[0-9a-f]{64}',a[0]), 'Initial adapter identity differs')


def compare_trajectory(old,new):
    compare_identity(old,new)
    for a,b in zip(old['result']['per_rank'],new['result']['per_rank']):
        require(len(a['rows']) == len(b['rows']) == 7, 'Seven reference rows required')
        for x,y in zip(a['rows'],b['rows']):
            for key in TRAJECTORY:
                require(x[key] == y[key], 'Exact old/new warmup/update mismatch: '+key)
    for x,y in zip(old['result']['aggregate'],new['result']['aggregate']):
        for key in ('loss','batch_index','batch_sha256','input_tokens','target_tokens','useful_model_training_flops_estimate'):
            require(x[key] == y[key], 'Exact old/new aggregate mismatch: '+key)


def verify_states(old, new, expected):
    a, b = old, new
    full = [item['path'] / 'worker/adapters.full.safetensors' for item in (a, b)]
    exact = {'full_adapters': equal_files(*full), 'ranks': []}
    header, _ = tensor_file(full[0])
    require(set(header) == set(expected) and all(header[n]['dtype'] == 'BF16'
            and header[n]['shape'] == shape for n, shape in expected.items()), 'Full adapter coverage/shape changed')
    for rank in range(6):
        metas = [stats.read(item['path'] / f'worker/rank{rank}.training-state.json') for item in (a, b)]
        require(metas[0] == metas[1], 'Paired state export metadata differs')
        meta = metas[0];names = list(expected)
        require(meta['format'] == 'sft_local_adapter_adam_state_v1' and meta['rank'] == rank
                and meta['world_size'] == 6 and meta['parameter_names'] == names
                and meta['full_adapter_file'] == 'adapters.full.safetensors', 'Adam metadata rank/coverage differs')
        files = [item['path'] / f'worker/rank{rank}.training-state.safetensors' for item in (a, b)]
        state_exact = equal_files(*files); state, steps = tensor_file(files[0])
        wanted = {f'parameter_{i}' for i in range(100)} | {f'optimizer_{i}_{label}' for i in range(100)
                    for label in ('step', 'exp_avg', 'exp_avg_sq')}
        require(set(state) == set(meta['tensors']) == wanted and len(steps) == 100
                and all(value == 6.0 for value in steps.values()), 'Incomplete Adam state or step differs from6')
        for i, name in enumerate(names):
            for label in ('parameter', 'step', 'exp_avg', 'exp_avg_sq'):
                key = f'parameter_{i}' if label == 'parameter' else f'optimizer_{i}_{label}'
                shape, dtype = ([], 'F32') if label == 'step' else (expected[name], 'BF16')
                record = meta['tensors'][key]
                require(state[key]['shape'] == shape and state[key]['dtype'] == dtype
                        and record['parameter_name'] == name and record['global_shape'] == shape
                        and record['local_shape'] == shape and record['distributed'] is False
                        and record['dtype'] == ('torch.float32' if label == 'step' else 'torch.bfloat16')
                        and (label == 'parameter' or record['optimizer_key'] == label), 'Adam tensor metadata differs')
        gradients = [item['path'] / f'worker/rank{rank}.gradients.safetensors' for item in (a, b)]
        grad_exact = equal_files(*gradients); grad, _ = tensor_file(gradients[0])
        require(set(grad) == {f'parameter_{i}' for i in range(100)} and all(
            grad[f'parameter_{i}']['dtype'] == 'BF16' and grad[f'parameter_{i}']['shape'] == expected[name]
            for i, name in enumerate(names)), 'Final gradient export coverage differs')
        exact['ranks'].append({'rank': rank, 'training_state': state_exact, 'final_gradients': grad_exact,
                              'finite': True, 'parameter_count': 100, 'Adam_step': 6})
    return exact




def retained_qualification(item, states):
    qualitypath = str(HERE/'e2b-compact-saved-quality-resume-20261008-independent-result-v1.json')
    quality,qualitysha = archived(item,qualitypath)
    require(qualitysha == '82bf46cb685edb11ec1a105eac55f74e9dff8e0eb7631df529268e7b28c8398f'
            and quality['automatic_promotion'] is False, 'Pinned native quality evidence differs')
    populations=quality['population_results']
    require(populations['old44']['within_point_and_upper95_margin'] is False
            and all(populations[k]['within_point_and_upper95_margin'] is True for k in ('fresh22','expanded66'))
            and all(populations[k]['margin_nats_per_token'] == .01 for k in populations),
            'Original/fresh/expanded quality verdict changed')
    for arm in ('selected','compact'):
        value=quality['saved_adapter_files'][arm+'_saved']
        require(value['tensor_count'] == 100
                and value['file_sha256'] == states[arm]['full_adapters']['reference_sha256'],
                'Native quality scored a different saved adapter')
    numericalpath=str(HERE/'e2b-compact-blind-dq-readout-resume-20261008-result-v1.json')
    numerical,numericalsha=archived(item,numericalpath)
    require(numericalsha == '15d9c0ab82157b1028d3690c9cf1e1f4c6a2fe82bc0d9647aebc1344ca65bebb'
            and numerical['limited_empirical_operation_qualification'] is True
            and numerical['original_strict_dQ_qualified'] is False
            and numerical['universal_hardware_error_bound_proven'] is False
            and numerical['whole_training_quality_qualified_by_this_reader'] is False
            and numerical['original_row_and_GQA_verdicts_unchanged'] is True
            and numerical['automatic_promotion'] is False, 'Limited empirical/original strict numerical verdict changed')
    return {'native_quality_sha256':qualitysha,'empirical_numerical_sha256':numericalsha,
            'population_results':populations,'original_strict_dQ_qualified':False,
            'limited_empirical_operation_qualification':True,'universal_hardware_error_bound_proven':False}

def analyze(prespec):
    require(stats.sha(HERE/'e2b_pointer_product_sft_readout_resume_20261008.py') == BASE_SHA
            and stats.sha(HERE/'analyze_sft_quality_pair_v1.py') == base.HELPER_SHA, 'Pinned stdlib helpers changed')
    pairs={};witnesses={};states={}
    for arm in ('selected','compact'):
        item=stats.load_job(Path(prespec['jobs'][arm]))
        plan,expected,runtime=new_admission(item,arm,prespec)
        old=stats.load_job(Path(plan['reference_jobs'][arm]))
        oldplan,oldexpected,oldruntime=old_admission(old,arm,plan)
        require(expected == oldexpected and training_argv(plan['sft_arguments']) == training_argv(oldplan['sft_arguments']),
                'Old/new training argv/architecture differs')
        compare_trajectory(old,item)
        states[arm]=verify_states(old,item,expected)
        pairs[arm]=(old,item,plan);witnesses[arm]={'new':runtime,'old':oldruntime}
    a,b=[pairs[k][1] for k in ('selected','compact')]
    compare_identity(a,b)
    for key in ('gpus','cpu_threads','worker_threads','max_ram_gib','max_gpu_memory_mib','environment',
                'timeout_seconds','kind','diagnostic_timing','decision'):
        require(a['job'][key] == b['job'][key], 'Matched pair resource/protocol differs: '+key)
    for key in ('boot_id','loaded_driver','uuids','environment','cores'):
        require(a['launch'][key] == b['launch'][key], 'Matched actual environment differs: '+key)
    require(datetime.fromisoformat(a['receipt']['finished_utc']) <= datetime.fromisoformat(b['launch']['started_utc']),
            'Controlled six-GPU arms overlap')
    plan=pairs['selected'][2]
    pairwall=sum(x['receipt']['wall_seconds'] for x in (a,b))
    require(pairwall <= plan['evaluation_budget']['pair_wall_seconds_max'], 'Matched pair exceeds cost limit')
    loops=[x['result']['measured_loop'] for x in (a,b)]
    qualifications=retained_qualification(a,states)
    evidence={str(Path(__file__)):stats.sha(Path(__file__))}
    for arm in ('selected','compact'):
        for item in pairs[arm][:2]:
            for name in ('job.json','launch.json','receipt.json','worker/result.json'):
                path=item['path']/name;evidence[str(path)]=stats.sha(path)
    return {'schema':'e2b_compact_pointer_SFT_six_update_readout_resume_20261008_v1',
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'status':'EXACT_RESPECTIVE_SIX_UPDATE_TRAJECTORIES_AND_COMPLETE_STATES_VERIFIED',
        'automatic_promotion':False,'GPU_calls':0,'original_strict_compact_numerical_qualified':False,
        'plan_sha256':PLAN_SHA,'protocol':PROTOCOL,'initial_and_runtime_identity_verified':True,
        'exact_reference_links':{arm:{'reference_job':str(pairs[arm][0]['path']),
            'new_job':str(pairs[arm][1]['path']),'all42_rank_rows_loss_gradient_exact':True,
            'all6_aggregate_losses_exact':True,'full100adapters_and_all6_rank400Adam_and100gradient_tensors_bytes_exact':True}
            for arm in pairs},'runtime_witnesses':witnesses,'export_state':states,'retained_qualification':qualifications,
        'quality_reuse':{'eligible_after_exact_reference_state':True,'new_quality_evaluations':0,
            'original44':'INCONCLUSIVE_UNCHANGED','fresh22_expanded66':'RETAINED_SINGLE_SEED_SIX_UPDATE_NATIVE_NLL_SUPPORT_ONLY',
            'empirical_compact_policy':'RETAINED_LIMITED_REPRESENTED_BF16_DOMAIN; ORIGINAL_STRICT_FAIL_UNCHANGED',
            'training_best_selection':False},
        'performance':{'selected_pointer':loops[0],'compact_pointer':loops[1],
            'throughput_change_pct':100*(loops[1]['input_tokens_per_second']/loops[0]['input_tokens_per_second']-1),
            'training_time_change_pct':100*(loops[1]['seconds']/loops[0]['seconds']-1),
            'training_energy_change_pct':100*(loops[1]['joules']/loops[0]['joules']-1),
            'joules_per_input_token':[l['joules']/274440 for l in loops],
            'joules_per_target_token':[l['joules']/4679 for l in loops],
            'throughput_gain_positive':loops[1]['seconds'] < loops[0]['seconds']},
        'pair_pipeline_wall_seconds':pairwall,'evidence_sha256':evidence,
        'limits':['One matched six-update seed and original assignment; no convergence or general hardware limit claim.',
            'Original strict dQ failure and original44 NLL uncertainty remain visible; no automatic best selection.',
            'Each arm links exactly to its respective old arm; arithmetic-changing compact and control states need not equal each other.',
            'Covering loop duration=max raw rank interval, board energy=sum six raw board energies; excludes setup/warmup/quality/export.',
            'Useful MFU uses the frozen training ledger and1124.1TF/s nominal reference, not a physics limit.',
            'No three-versus-six-update rate comparison, new profiling or repeated quality screen.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if not args.run:
        print(json.dumps({'status':'prepared_only','GPU_calls':0,'automatic_promotion':False}));return
    require(args.plan and args.output,'Declare CPU admission plan and exclusive output')
    prespec=stats.read(args.plan)
    require(prespec['dispatch_admitted'] is True and prespec['schema']=='e2b_compact_pointer_SFT_readout_preparation_v1',
            'Preparation has no CPU readout admission')
    for path,digest in prespec['source_sha256'].items():
        require(stats.sha(Path(path)) == digest,'Pinned readout source changed: '+path)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    require({36,37}.issubset(os.sched_getaffinity(0)),'Declared CPU36/37 unavailable')
    os.sched_setaffinity(0,{36,37})
    began,stop=time.monotonic(),threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic()-began>110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>2*2**30:
                os._exit(86)
    watcher=threading.Thread(target=guard,daemon=True);watcher.start()
    try:
        report=analyze(prespec)
        report['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),'max_CPU_threads':2,
            'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'RAM_cap_GiB':2,'worker_timeout_seconds':110,'Torch_imports':0,'GPU_contexts':0}
        with args.output.open('x') as stream:
            json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps({'status':report['status'],'output':str(args.output),'sha256':stats.sha(args.output),
            'performance':report['performance'],'CPU_resources':report['CPU_resources']}))
    finally:
        stop.set();watcher.join(timeout=1)


if __name__=='__main__':
    main()
