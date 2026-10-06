"""One full/midpoint pair and a common head call for the numerical blocker."""

from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import torch
import torch.distributed as dist

import natural17_learner_replay_v6 as capture
import qat_bf16_context32k_backward_v5 as controls
import qat_bf16_recomputed_policy_v5 as factory
import qat_bf16_softcap_logprobs_v1 as scoring
from qat_load_probe import require_lease, verify_rank_gpu
from learner_suffix_discriminator_v2 import atomic_new_json

R = controls.ROOT
IDENT = 'NATURAL17HIDDENCROSSOVER1'
O = R/'grpo_workstation_lab/experiments'/IDENT
UNIT = 'grpo-lab-natural17hiddencrossover1.service'
ACTIONS = (49, 88)


def gate():
    require_lease(controls.BASE)
    path = O/'manifest.json'
    manifest = json.loads(path.read_text())
    assert manifest['id'] == IDENT and manifest['optimizer_steps'] == 0
    for relative, digest in manifest['source_sha256'].items():
        assert hashlib.sha256((R/relative).read_bytes()).hexdigest() == digest, relative
    admission = json.loads((O/'parent_admission_v1.json').read_text())
    assert admission['manifest_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert admission['root_authorized_once'] is True
    deadline = time.monotonic()+30
    while not (O/'parent_owned_v1.json').is_file() and time.monotonic() < deadline:
        time.sleep(.1)
    owner = json.loads((O/'parent_owned_v1.json').read_text())
    FunctionType(controls.original_owner_gate.__code__,
        {**controls.__dict__, 'UNIT':UNIT, 'RUN_ID':IDENT})(manifest, owner)
    prior = json.loads((R/manifest['validated_capture_manifest']).read_text())
    return manifest, capture.validate_capture(capture.CAPTURE, prior)


def head_details(head, rows, targets, softcap):
    logits = head(rows)
    selected_before = logits.gather(1, targets[:,None]).squeeze(1).float()
    if softcap is not None:
        logits = torch.tanh(logits/softcap)*softcap
    selected_after = logits.gather(1, targets[:,None]).squeeze(1).float()
    normalizer = torch.logsumexp(logits.float(),dim=-1)
    values = torch.log_softmax(logits.float(),dim=-1).gather(1,targets[:,None]).squeeze(1)
    return {'head_batch_rows':rows.shape[0],'selected_pre_softcap':selected_before.tolist(),
            'selected_post_softcap':selected_after.tolist(),'logsumexp':normalizer.tolist(),
            'selected_logprobs':values.tolist()}


def run():
    manifest, case = gate()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = verify_rank_gpu(rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=20))
    started = time.monotonic()
    metadata = {'rank':rank,**identity,'worker_pid':os.getpid(),
        'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'],'source_sha256':manifest['source_sha256'],
        'optimizer_steps':0,'full32k_backward_qualified':False,'policy_numerical_qualified':False}
    atomic_new_json(O/f'rank_{rank}_started.json',metadata)
    try:
        policy = factory.make_policy(controls.BASE)
        policy, _ = factory.init_policy(policy,controls.BASE)
        policy.eval()
        all_ids = torch.tensor(case['prompt']+case['generated'],device='cuda',dtype=torch.long)
        all_positions = torch.tensor(case['action_positions'],device='cuda',dtype=torch.long)
        assert (all_ids.numel(),all_positions.numel()) == (1485,183)
        rows, native, full_scores = {}, {}, {}
        with torch.no_grad():
            for label,count in [('full',183),('midpoint',92)]:
                ids, positions = all_ids[:1302+count],all_positions[:count]
                hidden = policy(ids[None]).squeeze(0)
                full_scores[label] = scoring.selected_logprobs(hidden,policy.lm_head,ids,positions,
                    chunk_size=8,softcap=policy.config.final_logit_softcapping).tolist()
                rows[label] = hidden.index_select(0,positions[list(ACTIONS)]-1).clone()
                native[label] = {}
                for action in ACTIONS:
                    start = action//8*8
                    batch_positions = positions[start:min(start+8,count)]
                    details = head_details(policy.lm_head,hidden.index_select(0,batch_positions-1),
                        ids.index_select(0,batch_positions),policy.config.final_logit_softcapping)
                    native[label][str(action)] = {key:(value[action-start] if isinstance(value,list) else value)
                        for key,value in details.items()}
                del hidden
            combined = torch.cat([rows['full'],rows['midpoint'],rows['full'],rows['midpoint']])
            targets = all_ids.index_select(0,all_positions[list(ACTIONS)]).repeat(4)
            common = head_details(policy.lm_head,combined,targets,policy.config.final_logit_softcapping)
            differences = []
            for index,action in enumerate(ACTIONS):
                diff = (rows['full'][index].float()-rows['midpoint'][index].float()).abs()
                differences.append({'action_index':action,'hidden_position':case['action_positions'][action]-1,
                    'target_id':int(targets[index]),'actor_logprob':case['server_scores'][action],
                    'hidden_mean_abs':diff.mean().item(),'hidden_max_abs':diff.max().item(),
                    'hidden_changed_values':int(torch.count_nonzero(diff)),
                    'common_head_full_logprob':common['selected_logprobs'][index],
                    'common_head_midpoint_logprob':common['selected_logprobs'][index+2]})
            tensor_path = O/f'rank_{rank}_hidden_rows.pt'
            with tensor_path.open('xb') as stream:
                torch.save({label:value.cpu() for label,value in rows.items()},stream)
        assert all(torch.isfinite(torch.tensor(values)).all() for values in full_scores.values())
        atomic_new_json(O/f'rank_{rank}_result.json',{**metadata,'status':'matched_hidden_crossover_complete',
            'elapsed_seconds':time.monotonic()-started,'full_action_scores':full_scores,
            'actor_full_scores':case['server_scores'],'native_head_details':native,
            'common_eight_row_head':common,'row_differences':differences,
            'hidden_rows_sha256':hashlib.sha256(tensor_path.read_bytes()).hexdigest(),
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'no_extra_backbone_forward':True,'thresholds_unchanged':{'mean_abs':.02,'max_abs':.1}})
    except Exception:
        atomic_new_json(O/f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40)})
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run()
