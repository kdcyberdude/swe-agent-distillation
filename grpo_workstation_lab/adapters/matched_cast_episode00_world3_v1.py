"""One plain factory9 world3 replay of all24 complete fresh actor93 episode00 calls."""

import argparse
from datetime import timedelta
import json
import os
import re
from pathlib import Path
import time
import traceback
from types import FunctionType

import genuine_episode_world3_replay_v1 as cases
import real5_matched_cast_complete_episode_v1 as binding

ROOT, LAB = cases.ROOT, cases.LAB
IDENT='MATCHEDCASTEPISODE00WORLD3V1'
UNIT='grpo-lab-matchedcastepisode00world3v1.service'
require, digest, read_json = cases.require, cases.digest, cases.read_json


def preflight(path):
    path=Path(path).resolve()
    require(path == LAB/'experiments'/IDENT/'manifest.json', 'Exact root completedepisode manifest required')
    manifest=read_json(path)
    require(manifest.get('id')==IDENT and manifest.get('unit')==UNIT
        and manifest.get('kind')=='matched_cast_complete_episode_world3_parent_manifest_v1'
        and manifest.get('optimizer_steps')==0 and manifest.get('optimizer_admission') is False
        and manifest.get('thresholds_unchanged')==cases.THRESHOLDS and manifest.get('head_chunk_size')==128
        and manifest.get('allow_bf16_reduced_precision_reduction') is False
        and manifest.get('factory')=='qat_bf16_recomputed_policy_v9'
        and manifest.get('actor_arithmetic_candidate')=='QATSERVICEV93_emulate_precision_casts_true',
        'Exact fresh actor93/plainfactory9/no-update diagnostic scope required')
    pins=manifest['source_sha256']
    for relative,sha in pins.items():
        require(re.fullmatch('[0-9a-f]{64}',str(sha)), 'Invalid source digest')
        cases.pinned(ROOT/relative,pins)
    for name in (__file__, cases.__file__, binding.__file__,
                 LAB/'adapters/qat_bf16_recomputed_policy_v9.py',
                 LAB/'adapters/qat_bf16_world3_offload_policy_v1.py',
                 LAB/'adapters/qat_bf16_softcap_logprobs_v1.py'):
        cases.pinned(name,pins)
    evidence,segments=binding.validate_complete_episode_evidence(manifest['episode_evidence'],pins)
    require(len(segments)==24 and sum(len(c['generated']) for c in segments)==11606
        and max(len(c['prompt'])+len(c['generated']) for c in segments)==15951
        and [c['segment_index'] for c in segments]==list(range(24)),
        'Exact complete fresh episode00 all24calls/11606actions required')
    proof_path=cases.pinned(cases.HASH_PROOF,pins)
    proof=read_json(proof_path)
    require(proof['actual_full_sha256']==cases.CHECKPOINT_SHA,'Frozen checkpoint proof differs')
    stat=(ROOT/proof['model_path']).stat()
    require(all(a==b for a,b in [(stat.st_dev,proof['device']),(stat.st_ino,proof['inode']),
        (stat.st_size,proof['size_bytes']),(stat.st_mtime_ns,proof['mtime_ns'])]),'Previously hashed checkpoint identity changed')
    return manifest,evidence,segments


def make_policy(base):
    import qat_bf16_recomputed_policy_v9 as factory
    return factory.make_policy(base)


def run(path):
    manifest,evidence,segments=preflight(path)
    import torch
    import torch.distributed as dist
    import natural17_operation_trace_world3_v1 as controls
    import qat_bf16_softcap_logprobs_v1 as scoring
    from learner_suffix_discriminator_v2 import atomic_new_json
    output=Path(path).resolve().parent
    original=controls.previous.prior.controls
    controls.loader.require_loader_scope(original.BASE)
    admission=read_json(output/'parent_admission_v1.json')
    require(admission.get('root_authorized_once') is True and admission.get('manifest_sha256')==digest(path),
            'Original root first-call admission missing')
    deadline=time.monotonic()+30
    while not (output/'parent_owned_v1.json').exists() and time.monotonic()<deadline:
        time.sleep(.1)
    owner=read_json(output/'parent_owned_v1.json')
    FunctionType(original.original_owner_gate.__code__,{**original.__dict__,'UNIT':UNIT,'RUN_ID':IDENT})(manifest,owner)
    require(manifest['resource_request']['physical_gpu_indices']==[2,3,4]
        and manifest['resource_request']['gpu_uuids']==[r[1] for r in controls.EXPECTED_GPUS]
        and manifest['resource_request']['docker_slots']==0,'Exact three4090 root mapping required')
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);identity=controls.verify_rank_gpu(rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=20))
    started=time.monotonic();flag=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    metadata={'rank':rank,**identity,'worker_pid':os.getpid(),
        'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'],'source_sha256':manifest['source_sha256'],
        'optimizer_steps':0,'optimizer_admission':False,'policy_numerical_qualified':False,
        'genuine_K6_group_qualified':False,'complete_episode_reward_verified':True,
        'thresholds_unchanged':cases.THRESHOLDS,'actor_arithmetic_candidate':evidence['actor_arithmetic_candidate'],
        'original_service_owner':evidence['original_service_owner'],
        'rollout_id':evidence['completed_receipt']['rollout_id'],
        'episode_evidence':manifest['episode_evidence'],'factory':'qat_bf16_recomputed_policy_v9',
        'allow_bf16_reduced_precision_reduction':False,'head_chunk_size':128,
        'scope':'One immutable complete fresh actor93 episode00/all24learningcalls, plainfactory9 math and frozenworld3loader; allsampled actions. No oldactor92 episode/data, compiledmath corrections, optimizer or wholepolicy/K6 admission.'}
    atomic_new_json(output/f'rank_{rank}_started.json',metadata)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        policy=make_policy(original.BASE)
        policy,_=controls.loader.init_policy(policy,original.BASE)
        policy.eval()
        atomic_new_json(output/f'rank_{rank}_model_loaded.json',{**metadata,'elapsed_seconds':time.monotonic()-started})
        outputs=[];all_scores=[];all_actor=[]
        with torch.no_grad():
            for case in segments:
                ids=torch.tensor(case['prompt']+case['generated'],device='cuda',dtype=torch.long)
                positions=torch.tensor(case['action_positions'],device='cuda',dtype=torch.long)
                hidden=policy(ids[None]).squeeze(0)
                scores=scoring.selected_logprobs(hidden,policy.lm_head,ids,positions,
                    chunk_size=128,softcap=policy.config.final_logit_softcapping).tolist()
                metrics=cases.parity_metrics(scores,case['server_scores'])
                worst=sorted(range(len(scores)),key=lambda i:abs(scores[i]-case['server_scores'][i]),reverse=True)[:4]
                row={'segment_index':case['segment_index'],'native_request_id':case['native_request_id'],
                    'external_request_id':case['external_request_id'],'prompt_tokens':len(case['prompt']),
                    'action_tokens':len(case['generated']),'combined_tokens':len(ids),'learner_scores':scores,
                    'actor_raw_scores':case['server_scores'],'parity':metrics,
                    'worst_actions':[{'action_index':i,'position':case['action_positions'][i],
                        'token_id':case['generated'][i],'learner':scores[i],'actor':case['server_scores'][i]} for i in worst]}
                outputs.append(row);all_scores.extend(scores);all_actor.extend(case['server_scores'])
                atomic_new_json(output/f"rank_{rank}_segment_{case['segment_index']}.json",
                    {**metadata,**row,'elapsed_seconds':time.monotonic()-started})
                del hidden,ids,positions
        atomic_new_json(output/f'rank_{rank}_result.json',{**metadata,'status':'matched_cast_complete_episode_world3_complete',
            'model_loads':1,'backbone_forwards':24,'segments':outputs,'sampled_actions':len(all_scores),
            'max_combined_tokens':max(r['combined_tokens'] for r in outputs),
            'token_weighted_episode_parity':cases.parity_metrics(all_scores,all_actor),
            'all_segment_gates_passed':all(r['parity']['fixed_gate_passed'] for r in outputs),
            'elapsed_seconds':time.monotonic()-started,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank)})
    except Exception:
        atomic_new_json(output/f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40)})
        raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flag
        dist.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    run(parser.parse_args().manifest)
