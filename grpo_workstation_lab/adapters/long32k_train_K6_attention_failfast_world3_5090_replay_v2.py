"""Fixed-order candidate26 counterexample or complete postcompact subset qualification."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import long32k_train_K6_attention_two_arm_world3_5090_replay_v1 as frozen

ROOT, LAB = frozen.ROOT, frozen.LAB
controls, cases, factory = frozen.controls, frozen.cases, frozen.factory
require, read_json, digest = frozen.require, frozen.read_json, frozen.digest
IDENT = 'LONG32KTRAINK6ATTENTIONFAILFASTWORLD35090V2'
UNIT = 'grpo-lab-long32ktraink6attentionfailfastworld35090v2.service'
OUT = LAB / 'experiments' / IDENT
PORT = 29785
STRATEGY = 'fixed_order_candidate26_first_counterexample_or_all_actions_pass'
_scope = {**frozen.__dict__, 'IDENT': IDENT, 'UNIT': UNIT, 'OUT': OUT, 'PORT': PORT, '__file__': __file__}
_preflight = FunctionType(frozen.preflight.__code__.replace(co_consts=tuple(
    'long32k_train_K6_attention_failfast_world3_parent_manifest_v2'
    if value == 'long32k_train_K6_attention_two_arm_world3_parent_manifest_v1' else
    'long32k_train_K6_postcompaction_replay_independent_CPU_source_review_v2'
    if value == 'long32k_train_K6_postcompaction_replay_independent_CPU_source_review_v1' else value
    for value in frozen.preflight.__code__.co_consts)), _scope)


def preflight(path):
    manifest, evidence, segments = _preflight(path)
    require(manifest['diagnostic_strategy'] == STRATEGY
        and manifest['positive_subset_qualification_requires_every_postcompaction_action'] is True
        and manifest['negative_counterexample_may_stop_remaining_replay'] is True,
        'Exact fixed-order negative counterexample or complete positive scope required')
    return manifest, evidence, segments


def classify_candidate(rows, evidence):
    order = evidence['postcompaction_case_indices']
    require(rows and [row['segment_index'] for row in rows] == order[:len(rows)]
        and len(rows) <= len(order), 'Every evaluated case must be the exact original prefix')
    failed = [row for row in rows if row['collective_failing_ranks']]
    require(all(row['parity']['fixed_gate_passed'] or row['collective_failing_ranks'] for row in rows),
        'Every local counterexample must be part of the collective stop decision')
    require(not failed or failed == [rows[-1]], 'Stop immediately at the first candidate counterexample')
    count = sum(row['action_tokens'] for row in rows)
    complete = len(rows) == len(order) and count == evidence['postcompaction_actions']
    require(failed or complete, 'Partial positive observations cannot qualify the subset')
    return {'status': 'negative_candidate26_counterexample' if failed else 'complete_candidate26_subset_gate_pass',
        'candidate26_postcompaction_subset_qualified': complete and not failed,
        'negative_counterexample_found': bool(failed), 'partial_negative_scope': bool(failed) and not complete,
        'counterexample_failing_ranks': rows[-1]['collective_failing_ranks'] if failed else [],
        'evaluated_candidate_calls': len(rows), 'evaluated_candidate_actions': count,
        'remaining_unscored_postcompaction_calls': len(order)-len(rows),
        'remaining_unscored_postcompaction_actions': evidence['postcompaction_actions']-count,
        'whole_K6_training_admission': False, 'optimizer_admission': False}


def rank_decision(statuses):
    require(len(statuses) == 3 and all(type(value) is int and value in (0, 1, 2) for value in statuses),
        'All three ranks must report pass0, finite-counterexample1 or scoring-error2')
    return {'failing_ranks': [rank for rank,value in enumerate(statuses) if value == 1],
        'error_ranks': [rank for rank,value in enumerate(statuses) if value == 2]}


def run(path):
    manifest, evidence, segments = preflight(path)
    import torch
    import torch.distributed as dist
    import qat_full_update as old
    import qat_bf16_softcap_logprobs_v1 as scoring
    import qat_actor_native_marlin_linear_v4 as native
    from learner_suffix_discriminator_v2 import atomic_new_json
    original = controls.previous.prior.controls
    controls.loader.require_loader_scope(original.BASE)
    admission = read_json(OUT / 'parent_admission_v1.json')
    require(admission.get('root_authorized_once') is True and admission['manifest_sha256'] == digest(path), 'Root admission required')
    deadline = time.monotonic()+30
    while not (OUT / 'parent_owned_v1.json').exists() and time.monotonic() < deadline: time.sleep(.1)
    FunctionType(original.original_owner_gate.__code__, {**original.__dict__, 'UNIT': UNIT, 'RUN_ID': IDENT})(
        manifest, read_json(OUT / 'parent_owned_v1.json'))
    rank = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank)
    identity = controls.verify_rank_gpu(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    started = time.monotonic(); prior_precision = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'diagnostic_strategy': STRATEGY, 'validation_only': False, 'training_role_eligible': True,
        'diagnostic_only': True, 'optimizer_steps': 0, 'optimizer_admission': False,
        'whole_K6_training_admission': False, 'canonical_matched_policy_qualified': False,
        'thresholds_unchanged': cases.THRESHOLDS, 'head_chunk_size': 128,
        'allow_bf16_reduced_precision_reduction': False,
        'actual_postcompaction_evidence': manifest['actual_postcompaction_evidence'],
        'total_raw_agent_calls': evidence['total_raw_agent_calls'], 'total_raw_agent_actions': evidence['total_raw_agent_actions'],
        'total_postcompaction_calls': evidence['postcompaction_calls'], 'total_postcompaction_actions': evidence['postcompaction_actions'],
        'non_postcompaction_action_parity': 'not_evaluated_by_this_subset_diagnostic'}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        policy = factory.make_policy(original.BASE)
        policy, _ = controls.loader.init_policy(policy, original.BASE)
        policy.eval()
        require({id(policy.config), *(id(layer.self_attn.config) for layer in policy.text_model.layers)} == {id(policy.config)},
            'All60 attention layers must share the same switched config')
        parameters = {name:id(value) for name,value in policy.named_parameters()}
        topology = [(id(module), id(getattr(module.forward, '__func__', module.forward))) for module in policy.modules()]
        fingerprints = old.frozen_base_fingerprints(policy)
        cache_identity = (id(native._CPU_CACHE), id(native._GPU_CACHE), native.CPU_LIMIT_BYTES, native.GPU_LAYER_LIMIT_BYTES)
        atomic_new_json(OUT / f'rank_{rank}_model_loaded.json', {**metadata, 'elapsed_seconds':time.monotonic()-started})

        def score_case(case, phase, backend):
            policy.config._attn_implementation = backend
            ids = torch.tensor(case['prompt']+case['generated'],dtype=torch.long,device='cuda')
            positions = torch.tensor(case['action_positions'],dtype=torch.long,device='cuda')
            hidden = policy(ids[None]).squeeze(0)
            actual = scoring.selected_logprobs(hidden,policy.lm_head,ids,positions,
                chunk_size=128,softcap=policy.config.final_logit_softcapping).tolist()
            row = {key:case[key] for key in ('segment_index','episode_segment_index','rollout_index',
                'rollout_id','seed','resum_segment_index','native_request_id','external_request_id')}
            row.update(prompt_tokens=len(case['prompt']),action_tokens=len(case['generated']),combined_tokens=len(ids),
                learner_scores=actual,original_actor_raw_scores=case['server_scores'],
                parity=cases.parity_metrics(actual,case['server_scores']))
            atomic_new_json(OUT / f'rank_{rank}_{phase}_segment_{case["segment_index"]}.json',{**metadata,**row})
            del hidden,ids,positions
            return row

        candidate_rows, attribution = [], None
        with torch.no_grad():
            for case in segments:
                row, local_error = None, None
                try:
                    row = score_case(case, *frozen.ARMS[1])
                    local_status = 0 if row['parity']['fixed_gate_passed'] else 1
                except Exception:
                    local_error = traceback.format_exc(limit=20); local_status = 2
                status = torch.tensor([local_status], dtype=torch.int32, device='cuda')
                reports = [torch.empty_like(status) for _ in range(dist.get_world_size())]
                dist.all_gather(reports, status)
                decision = rank_decision([int(value.item()) for value in reports])
                require(not decision['error_ranks'], 'Collective candidate scoring error on ranks '+
                    str(decision['error_ranks'])+'; local error: '+str(local_error))
                row['collective_failing_ranks'] = decision['failing_ranks']; candidate_rows.append(row)
                atomic_new_json(OUT / f'rank_{rank}_collective_candidate_segment_{case["segment_index"]}.json',
                    {**metadata, 'segment_index':case['segment_index'], 'local_gate_passed':row['parity']['fixed_gate_passed'], **decision})
                if decision['failing_ranks']:
                    attribution = score_case(case, *frozen.ARMS[0])
                    require(attribution['segment_index'] == row['segment_index'], 'Attribution must use the same actual failing call')
                    break
        outcome = classify_candidate(candidate_rows, evidence)
        old.assert_frozen_base(policy)
        require(parameters == {name:id(value) for name,value in policy.named_parameters()}
            and topology == [(id(module), id(getattr(module.forward, '__func__', module.forward))) for module in policy.modules()]
            and old.frozen_base_fingerprints(policy) == fingerprints
            and cache_identity == (id(native._CPU_CACHE), id(native._GPU_CACHE), native.CPU_LIMIT_BYTES, native.GPU_LAYER_LIMIT_BYTES),
            'Parameter/module/native-cache objects or frozen sentinels changed')
        actual = [value for row in candidate_rows for value in row['learner_scores']]
        expected = [value for row in candidate_rows for value in row['original_actor_raw_scores']]
        atomic_new_json(OUT / f'rank_{rank}_result.json',{**metadata, **outcome, 'model_loads':1,
            'candidate26_evaluated_original_prefix':candidate_rows, 'same_failing_call_factory25_attribution':attribution,
            'candidate26_evaluated_action_parity':cases.parity_metrics(actual,expected),
            'parameter_module_native_cache_objects_and_frozen_sentinels_unchanged':True,
            'native_cache_readout':native.cache_readout(), 'actual_compactions':evidence['actual_compactions'],
            'elapsed_seconds':time.monotonic()-started,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'scope':'Fixed original call order. Negative counterexample may leave later postcompact actions unscored and is explicitly partial. Positive subset gate requires every original postcompact action. All six raw outcomes/actions remain bound; no whole-K6 optimizer or canonical policy qualification.'})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40)})
        raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prior_precision
        dist.destroy_process_group()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    if args.preflight_only:preflight(args.manifest)
    else:run(args.manifest)
