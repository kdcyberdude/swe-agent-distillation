"""One frozen5090 model load; all genuine TRAIN K6 post-compaction actions, no update."""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import long32k_summary_attention_two_arm_world3_5090_replay_v4 as previous
import long32k_train_K6_replay_binding_v1 as binding

ROOT, LAB = previous.ROOT, previous.LAB
controls = previous._scope['controls']
cases = previous._scope['cases']
factory = previous._scope['factory']
candidate_attention = previous._scope['candidate_attention']
original_attention = previous._scope['original_attention']
ARMS = previous._scope['ARMS']
require, read_json, digest = cases.require, cases.read_json, cases.digest
IDENT = 'LONG32KTRAINK6ATTENTIONPAIRWORLD35090V1'
UNIT = 'grpo-lab-long32ktraink6attentionpairworld35090v1.service'
OUT = LAB / 'experiments' / IDENT
PORT = 29784


def check_budget(budget, evidence, evidence_sha, request):
    require(budget['kind'] == 'root_actual_count_based_postcompaction_replay_budget_v1'
        and budget['root_authorized'] is True and budget['actual_evidence_sha256'] == evidence_sha
        and budget['postcompaction_calls'] == evidence['postcompaction_calls']
        and budget['postcompaction_actions'] == evidence['postcompaction_actions']
        and budget['postcompaction_combined_tokens_sum'] == evidence['postcompaction_combined_tokens_sum']
        and budget['postcompaction_combined_tokens_squared_sum'] == evidence['postcompaction_combined_tokens_squared_sum']
        and budget['postcompaction_head_chunks128'] == evidence['postcompaction_head_chunks128']
        and budget['postcompaction_max_combined_tokens'] == evidence['postcompaction_max_combined_tokens']
        and budget['arms'] == 2 and budget['model_loads'] == 1
        and budget['no_action_scope_reduction'] is True
        and type(request['timeout_seconds']) is int and request['timeout_seconds'] > 0
        and budget['admitted_timeout_seconds'] == request['timeout_seconds']
        and type(budget['estimated_work_seconds']) in (int, float)
        and math.isfinite(budget['estimated_work_seconds']) and budget['estimated_work_seconds'] > 0
        and budget['estimated_work_seconds'] <= request['timeout_seconds'],
        'Root budget must bind actual complete case/action/context counts without shrinking scope')


def preflight(path):
    path = Path(path).resolve(); manifest = read_json(path)
    require(path == OUT / 'manifest.json' and manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['kind'] == 'long32k_train_K6_attention_two_arm_world3_parent_manifest_v1'
        and manifest['optimizer_steps'] == 0 and manifest['optimizer_admission'] is False
        and manifest['validation_only'] is False and manifest['training_role_eligible'] is True
        and manifest['diagnostic_only'] is True and manifest['whole_K6_training_admission'] is False
        and manifest['canonical_matched_policy_qualified'] is False
        and manifest['thresholds_unchanged'] == cases.THRESHOLDS
        and manifest['head_chunk_size'] == 128 and manifest['allow_bf16_reduced_precision_reduction'] is False,
        'Exact genuine TRAIN post-compaction subset diagnostic; no optimizer admission')
    request = manifest['resource_request']
    require(request['physical_gpu_indices'] == [0, 1, 5]
        and request['gpu_uuids'] == [row[1] for row in controls.EXPECTED_GPUS]
        and request['ports'] == [PORT] and request['cpu_threads'] == 12
        and request['host_ram_peak_gib_estimate'] == 112 and request['host_ram_reserve_gib'] == 16
        and request['timeout_stop_seconds'] == 30 and request['docker_slots'] == 0,
        'Frozen bounded three5090 world3 resources required')
    pins = manifest['source_sha256']
    for relative in pins: cases.pinned(ROOT / relative, pins)
    for source in (__file__, binding.__file__, factory.__file__, previous.__file__,
                   candidate_attention.__file__, original_attention.__file__):
        cases.pinned(source, pins)
    proof = read_json(cases.pinned(cases.HASH_PROOF, pins)); stat = (ROOT / proof['model_path']).stat()
    require(proof['actual_full_sha256'] == cases.CHECKPOINT_SHA and
        (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) ==
        tuple(proof[key] for key in ('device', 'inode', 'size_bytes', 'mtime_ns')), 'Canonical checkpoint identity changed')
    review = read_json(cases.pinned(manifest['independent_source_review']['path'], pins))
    require(digest(manifest['independent_source_review']['path']) == manifest['independent_source_review']['sha256']
        and review['kind'] == 'gemma_tiled_efficient_training_v9_independent_CPU_source_review_v1'
        and review['status'] == 'pass' and review['attention_helper_sha256'] == digest(candidate_attention.__file__)
        and review['factory26_sha256'] == digest(factory.__file__), 'Unchanged focused attention source review required')
    binding_review_spec = manifest['independent_binding_review']
    binding_review = read_json(cases.pinned(binding_review_spec['path'], pins))
    require(digest(binding_review_spec['path']) == binding_review_spec['sha256']
        and binding_review['kind'] == 'long32k_train_K6_postcompaction_replay_independent_CPU_source_review_v1'
        and binding_review['status'] == 'pass'
        and binding_review['binder_sha256'] == digest(binding.__file__)
        and binding_review['replay_entry_sha256'] == digest(__file__), 'Focused all-six binding source review required')
    evidence, segments = binding.validate(manifest['actual_postcompaction_evidence'], pins)
    require(evidence['actual_compactions'] > 0 and evidence['partition'] == 'train'
        and evidence['planned_rollouts'] == 6 and evidence['whole_K6_training_admission'] is False
        and len(segments) == evidence['postcompaction_calls'] and segments
        and all(x['resum_segment_index'] > 0 for x in segments), 'Every actual post-compaction case across all six required')
    budget_spec = manifest['actual_count_based_runtime_budget']
    budget_path = cases.pinned(budget_spec['path'], pins)
    require(digest(budget_path) == budget_spec['sha256'], 'Actual count-based root budget changed')
    budget = read_json(budget_path)
    check_budget(budget, evidence, manifest['actual_postcompaction_evidence']['sha256'], request)
    for reference in budget['measured_reference_proofs']:
        require(digest(cases.pinned(reference['path'], pins)) == reference['sha256'], 'Measured budget reference changed')
    require(bool(budget['measured_reference_proofs']), 'Measured workload cost anchor required')
    return manifest, evidence, segments


def run(path):
    manifest, evidence, segments = preflight(path)
    import torch
    import torch.distributed as dist
    import qat_full_update as old
    import qat_bf16_softcap_logprobs_v1 as scoring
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
        'validation_only': False, 'training_role_eligible': True, 'diagnostic_only': True,
        'optimizer_steps': 0, 'optimizer_admission': False, 'whole_K6_training_admission': False,
        'canonical_matched_policy_qualified': False, 'thresholds_unchanged': cases.THRESHOLDS,
        'head_chunk_size': 128, 'allow_bf16_reduced_precision_reduction': False,
        'actual_postcompaction_evidence': manifest['actual_postcompaction_evidence'],
        'total_raw_agent_calls': evidence['total_raw_agent_calls'], 'total_raw_agent_actions': evidence['total_raw_agent_actions'],
        'non_postcompaction_action_parity': 'not_evaluated_by_this_subset_diagnostic'}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        policy = factory.make_policy(original.BASE)
        policy, _ = controls.loader.init_policy(policy, original.BASE)
        policy.eval()
        require({id(policy.config), *(id(layer.self_attn.config) for layer in policy.text_model.layers)} == {id(policy.config)},
            'All60 attention layers must share the same switched config')
        parameters = {name: id(value) for name,value in policy.named_parameters()}
        fingerprints = old.frozen_base_fingerprints(policy)
        atomic_new_json(OUT / f'rank_{rank}_model_loaded.json', {**metadata, 'elapsed_seconds':time.monotonic()-started})
        phases = {}
        with torch.no_grad():
            for phase, backend in ARMS:
                policy.config._attn_implementation = backend
                all_actual, all_expected, rows = [], [], []
                for case in segments:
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
                    rows.append(row); all_actual.extend(actual); all_expected.extend(case['server_scores'])
                    atomic_new_json(OUT / f'rank_{rank}_{phase}_segment_{case["segment_index"]}.json',{**metadata,**row})
                    del hidden,ids,positions
                require(len(all_actual) == evidence['postcompaction_actions'], 'Every genuine post-compaction action required')
                old.assert_frozen_base(policy)
                require(parameters == {name:id(value) for name,value in policy.named_parameters()}
                    and old.frozen_base_fingerprints(policy) == fingerprints,'Parameters or frozen sentinels changed')
                phases[phase] = {'segments':rows,'all_postcompaction_actions':len(all_actual),
                    'all_action_parity':cases.parity_metrics(all_actual,all_expected),
                    'every_call_gate_passed':all(x['parity']['fixed_gate_passed'] for x in rows),
                    'parameter_objects_and_frozen_sentinels_unchanged':True,'whole_K6_training_admission':False}
        atomic_new_json(OUT / f'rank_{rank}_result.json',{**metadata,
            'status':'complete_actual_TRAIN_K6_postcompaction_two_arm_diagnostic_replay','model_loads':1,'phases':phases,
            'actual_compactions':evidence['actual_compactions'],'elapsed_seconds':time.monotonic()-started,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'scope':'Every original post-compaction agent action across all six TRAIN episodes; both unchanged attention arms. Full raw ordinary actions/outcomes retained but not scored here. Subset gate cannot admit whole-K6 optimizer or canonical policy.'})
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
