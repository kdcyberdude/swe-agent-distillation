"""Two pinned real calls, one frozen model load, unchanged attention25/26 scoring."""
import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
IDENT = 'RESUMEPOLICYCOUNTEREXAMPLEPROBE1'
UNIT = 'grpo-lab-resumepolicycounterexampleprobe1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/resume_policy_counterexample_probe_v1.json'
THRESHOLDS = {'mean_abs': .02, 'max_abs': .1}
PORT = 29790


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def checked(spec):
    path = Path(spec['path']).resolve()
    require(path.is_relative_to(ROOT) and digest(path) == spec['sha256'], 'Pinned receipt changed: '+str(path))
    return read(path)


def selected_cases(config):
    """Reuse sealed source binding, then compare selected arrays without walking its raw graph."""
    old = checked(config['old_prepared_rollouts'])
    audit = checked(config['old_actual_audit_rank1'])
    recovered = checked(config['all6_recovered_evidence'])
    terminal = checked(config['all6_binding_terminal'])
    require(terminal['status'] == 'pass' and terminal['original_source_action_rejoin_complete'] is True
        and terminal['source_pins_rejoined'] == 284994
        and terminal['actual_output']['sha256'] == config['all6_recovered_evidence']['sha256'],
        'Actual full CPU binding not verified')
    rollout = old[0]; segment = rollout['segments'][13]
    positions = [i for i, value in enumerate(segment['action_mask']) if value]
    prompt_length = positions[0]
    require(positions == list(range(prompt_length, len(segment['input_ids']))), 'Original complete contiguous action scope changed')
    row = next(x for x in audit['raw_segments'] if x['rollout_id'] == rollout['rollout_id'] and x['segment_index'] == 13)
    require(row['positions'] == positions and row['behavior_logprobs'] == [segment['old_logprobs'][i] for i in positions]
        and row['behavior_logprobs'][7] == -6.363884925842285 and row['current_logprobs'][7] == -11.025127410888672,
        'The original concrete numerical counterexample changed')
    first, post = config['cases']
    require(first['prompt'] == segment['input_ids'][:prompt_length]
        and first['generated'] == segment['input_ids'][prompt_length:]
        and first['action_positions'] == positions and first['server_scores'] == row['behavior_logprobs']
        and first['rollout_id'] == rollout['rollout_id'] and first['segment_index'] == 13,
        'Old selected call differs from immutable full-context prepared capture')
    original = recovered['all_agent_cases'][28]
    require(post == {**original, 'case_label': 'first_genuine_TRAIN_postcompaction_call'}
        and recovered['postcompaction_case_indices'][0] == 28 and post['resum_segment_index'] == 1
        and recovered['planned_rollouts'] == 6 and recovered['actual_compactions'] == 15,
        'Genuine selected postcompaction call changed')
    for case in (first, post):
        n = len(case['generated']); p = len(case['prompt'])
        require(n > 0 and p+n <= 32768 and case['action_positions'] == list(range(p,p+n))
            and len(case['server_scores']) == n and all(math.isfinite(x) for x in case['server_scores']),
            'Whole actual prompt and every actual action must remain within 32768')
    for case, spec in zip((first,post),config['selected_actor_capture_files']):
        training = Path(spec['training_calls']['path'])
        raw_http = Path(spec['actual_http_calls']['path'])
        require(digest(training) == spec['training_calls']['sha256'] and digest(raw_http) == spec['actual_http_calls']['sha256'],
            'Original raw actor capture changed')
        calls = [json.loads(line) for line in training.read_text().splitlines()]
        captured = next(x for x in calls if x['rollout_id'] == case['rollout_id']
            and x['segment_index'] == case['episode_segment_index'])
        require(captured['prompt_token_ids'] == case['prompt'] and captured['completion_token_ids'] == case['generated']
            and captured['selected_logprobs'] == case['server_scores'] and captured['training_eligible'] is True,
            'Original full acting prompt/action/score arrays changed')
        http = next(x for x in map(json.loads,raw_http.read_text().splitlines())
            if json.loads(x['response_body_utf8'])['id'] == case['external_request_id'])
        request = json.loads(http['request_body_utf8'])
        require(http['http_status'] == 200 and http['request_kind'] == 'agent'
            and request['temperature'] == 1 and request['top_p'] == 1 and request['top_k'] == 0
            and request.get('min_p',0) == 0 and request.get('frequency_penalty',0) == 0
            and request.get('presence_penalty',0) == 0 and request.get('repetition_penalty',1) == 1
            and request.get('n',1) == 1 and request['max_tokens'] == 2048,
            'Original neutral behavior density controls changed')
        require(len(spec['all3PP']) == 3 and [x['pp_rank'] for x in spec['all3PP']] == [0,1,2], 'All3 actual PP receipts required')
        for rank in spec['all3PP']:
            checked(rank['before']); checked(rank['after'])
    require(config['selected_action_tokens'] == sum(len(x['generated']) for x in (first,post)), 'Selected action count changed')
    return [first, post]


def preflight(path):
    path = Path(path).resolve(); manifest = read(path)
    require(path == OUT/'manifest.json' and manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['thresholds_unchanged'] == THRESHOLDS and manifest['optimizer_steps'] == 0
        and manifest['optimizer_admission'] is False and manifest['whole_K6_training_admission'] is False
        and manifest['canonical_matched_policy_qualified'] is False,
        'Exact diagnostic namespace and unchanged gates required')
    request = manifest['resource_request']
    require(request['physical_gpu_indices'] == [0,1,5] and request['ports'] == [PORT]
        and request['cpu_threads'] == 12 and request['host_ram_peak_gib_estimate'] == 112
        and request['host_ram_reserve_gib'] == 16 and request['timeout_seconds'] == 3600
        and request['timeout_stop_seconds'] == 30 and request['docker_slots'] == 0,
        'Bounded frozen three5090 resource scope changed')
    for relative, expected in manifest['source_sha256'].items():
        require(digest(ROOT/relative) == expected, 'Source changed: '+relative)
    config = checked(manifest['selected_call_configuration'])
    require(config['thresholds_unchanged'] == THRESHOLDS and config['model_loads'] == 1
        and config['backbone_forwards'] == 4 and config['optimizer_admission'] is False,
        'Two cases, two unchanged arms, one load required')
    proof = checked(config['checkpoint_full_hash_proof'])
    current = checked(config['current_checkpoint_full_hash_and_identity']); stat = Path(current['model_path']).stat()
    identity = current['current_file_identity']
    require(current['status'] == 'pass' and current['original_full_hash_matches'] is True
        and current['model_modified'] is False and current['sha256'] == proof['actual_full_sha256'] == config['base_sha256']
        and Path(current['model_path']).resolve() == (ROOT/proof['model_path']).resolve()
        and (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns) == tuple(identity[k] for k in ('device','inode','size','mtime_ns')),
        'Fresh full-hash checkpoint identity changed')
    return manifest, config, selected_cases(config)


def run(path):
    manifest, config, selected = preflight(path)
    import torch
    import torch.distributed as dist
    import long32k_train_K6_attention_two_arm_world3_5090_replay_v1 as frozen
    import qat_full_update as old
    import qat_bf16_softcap_logprobs_v1 as scoring
    import qat_actor_native_marlin_linear_v4 as native
    from learner_suffix_discriminator_v2 import atomic_new_json
    controls, factory, cases = frozen.controls, frozen.factory, frozen.cases
    original = controls.previous.prior.controls
    controls.loader.require_loader_scope(original.BASE)
    admission = read(OUT/'parent_admission_v1.json')
    require(admission['root_authorized_once'] is True and admission['manifest_sha256'] == digest(path), 'Root admission required')
    deadline = time.monotonic()+30
    while not (OUT/'parent_owned_v1.json').exists() and time.monotonic()<deadline:
        time.sleep(.1)
    FunctionType(original.original_owner_gate.__code__, {**original.__dict__,'UNIT':UNIT,'RUN_ID':IDENT})(
        manifest, read(OUT/'parent_owned_v1.json'))
    rank = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank)
    identity = controls.verify_rank_gpu(rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=20))
    started = time.monotonic(); prior_precision = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    metadata = {'rank':rank, **identity, 'worker_pid':os.getpid(),
        'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'],'source_sha256':manifest['source_sha256'],
        'diagnostic_only':True,'optimizer_steps':0,'optimizer_admission':False,'whole_K6_training_admission':False,
        'canonical_matched_policy_qualified':False,'thresholds_unchanged':THRESHOLDS,
        'head_chunk_size':128,'allow_bf16_reduced_precision_reduction':False,
        'selected_call_configuration':manifest['selected_call_configuration']}
    atomic_new_json(OUT/f'rank_{rank}_started.json',metadata)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        policy = factory.make_policy(original.BASE)
        policy, _ = controls.loader.init_policy(policy,original.BASE); policy.eval()
        require({id(policy.config),*(id(x.self_attn.config) for x in policy.text_model.layers)} == {id(policy.config)},
            'All60 layers must share the switched attention config')
        parameters = {name:id(value) for name,value in policy.named_parameters()}
        fingerprints = old.frozen_base_fingerprints(policy)
        atomic_new_json(OUT/f'rank_{rank}_model_loaded.json',{**metadata,'elapsed_seconds':time.monotonic()-started})
        rows = []
        with torch.no_grad():
            for case in selected:
                for phase, backend in frozen.ARMS:
                    row, error = None, None; call_started = time.monotonic()
                    try:
                        policy.config._attn_implementation = backend
                        ids = torch.tensor(case['prompt']+case['generated'],dtype=torch.long,device='cuda')
                        positions = torch.tensor(case['action_positions'],dtype=torch.long,device='cuda')
                        hidden = policy(ids[None]).squeeze(0)
                        actual = scoring.selected_logprobs(hidden,policy.lm_head,ids,positions,
                            chunk_size=128,softcap=policy.config.final_logit_softcapping).tolist()
                        row = {k:case[k] for k in ('case_label','segment_index','rollout_id','resum_segment_index',
                            'native_request_id','external_request_id')}
                        row.update(phase=phase,prompt_tokens=len(case['prompt']),action_tokens=len(case['generated']),
                            combined_tokens=len(ids),learner_scores=actual,original_actor_raw_scores=case['server_scores'],
                            parity=cases.parity_metrics(actual,case['server_scores']),elapsed_seconds=time.monotonic()-call_started)
                        atomic_new_json(OUT/f'rank_{rank}_{phase}_{case["case_label"]}.json',{**metadata,**row})
                        del hidden, ids, positions
                    except Exception:
                        error = traceback.format_exc(limit=20)
                    status = torch.tensor([int(error is not None)],dtype=torch.int32,device='cuda')
                    statuses = [torch.empty_like(status) for _ in range(3)]; dist.all_gather(statuses,status)
                    failing = [i for i,x in enumerate(statuses) if x.item()]
                    require(not failing,'Collective scoring error on ranks '+str(failing)+'; local '+str(error))
                    rows.append(row)
        old.assert_frozen_base(policy)
        require(parameters == {name:id(value) for name,value in policy.named_parameters()}
            and fingerprints == old.frozen_base_fingerprints(policy),'Frozen base or parameter objects changed')
        atomic_new_json(OUT/f'rank_{rank}_result.json',{**metadata,'status':'complete_two_actual_calls_two_unchanged_attention_arms',
            'model_loads':1,'backbone_forwards':4,'selected_action_tokens':config['selected_action_tokens'],
            'rows':rows,'parameter_objects_and_frozen_sentinels_unchanged':True,'native_cache_readout':native.cache_readout(),
            'elapsed_seconds':time.monotonic()-started,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'scope':'Concrete historical outlier plus first genuine TRAIN postcompaction call. All selected actions/full context preserved. Partial diagnostic cannot qualify full K6, factual summaries, exact native VJP or optimizer.'})
    except Exception:
        atomic_new_json(OUT/f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40)}); raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prior_precision
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--preflight-only',action='store_true'); args = parser.parse_args()
    if args.preflight_only: preflight(args.manifest)
    else: run(args.manifest)
