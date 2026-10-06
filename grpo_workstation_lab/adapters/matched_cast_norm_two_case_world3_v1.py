"""One load, two source-supported RMS arms on genuine fresh cases0/13."""
from datetime import timedelta
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import matched_cast_episode00_world3_v1 as prior
import qat_actor_matched_cast_rmsnorm_v1 as norm

ROOT,LAB=prior.ROOT,prior.LAB
IDENT='MATCHEDCASTNORMTWOCASEWORLD3V1'
UNIT='grpo-lab-matchedcastnormtwocaseworld3v1.service'
require,digest,read_json=prior.require,prior.digest,prior.read_json
cases,binding=prior.cases,prior.binding
_base_preflight=FunctionType(prior.preflight.__code__,{**prior.__dict__,'IDENT':IDENT,'UNIT':UNIT,'__file__':__file__})
ARMS=(('rsqrt_single_round',False),('actor93_preweight_BF16',True))


def preflight(path):
    manifest,evidence,segments=_base_preflight(path)
    require(manifest.get('norm_arms')==[name for name,_ in ARMS] and manifest.get('segment_indices')==[0,13],
        'Only bounded two RMS variants/two genuine cases required')
    cases.pinned(norm.__file__,manifest['source_sha256'])
    require(manifest['source_sha256'].get(str(Path(norm.__file__).resolve().relative_to(ROOT)))==digest(norm.__file__),
        'New weightedRMS source missing')
    return manifest,evidence,[segments[i] for i in (0,13)]


def make_policy(base):return norm.select_actor_matched_cast_rmsnorm(prior.make_policy(base))


def run(path):
    manifest,evidence,segments=preflight(path)
    import torch
    import torch.distributed as dist
    import natural17_operation_trace_world3_v1 as controls
    import qat_bf16_softcap_logprobs_v1 as scoring
    from learner_suffix_discriminator_v2 import atomic_new_json
    output=Path(path).resolve().parent;original=controls.previous.prior.controls
    controls.loader.require_loader_scope(original.BASE)
    admission=read_json(output/'parent_admission_v1.json')
    require(admission.get('root_authorized_once') is True and admission.get('manifest_sha256')==digest(path),'Original root admission differs')
    deadline=time.monotonic()+30
    while not (output/'parent_owned_v1.json').exists() and time.monotonic()<deadline:time.sleep(.1)
    owner=read_json(output/'parent_owned_v1.json')
    FunctionType(original.original_owner_gate.__code__,{**original.__dict__,'UNIT':UNIT,'RUN_ID':IDENT})(manifest,owner)
    require(manifest['resource_request']['physical_gpu_indices']==[2,3,4]
        and manifest['resource_request']['gpu_uuids']==[r[1] for r in controls.EXPECTED_GPUS]
        and manifest['resource_request']['docker_slots']==0,'Exact4090 mapping required')
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);identity=controls.verify_rank_gpu(rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=20))
    started=time.monotonic();flag=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    metadata={'rank':rank,**identity,'worker_pid':os.getpid(),'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'],'source_sha256':manifest['source_sha256'],'optimizer_steps':0,'optimizer_admission':False,
        'policy_numerical_qualified':False,'thresholds_unchanged':cases.THRESHOLDS,'episode_evidence':manifest['episode_evidence'],
        'actor_arithmetic_candidate':evidence['actor_arithmetic_candidate'],'head_chunk_size':128,'allow_bf16_reduced_precision_reduction':False,
        'scope':'Two genuine fresh93 cases0/13, all216+35actions. Only361 weighted RMS variants; unchangedunweightedV, RoPE,attention,MLP,residuals/head/loader. One model load. No optimizer/fullK6 admission.'}
    atomic_new_json(output/f'rank_{rank}_started.json',metadata)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        policy=make_policy(original.BASE);policy,_=controls.loader.init_policy(policy,original.BASE);policy.eval()
        atomic_new_json(output/f'rank_{rank}_model_loaded.json',{**metadata,'elapsed_seconds':time.monotonic()-started})
        phases={}
        with torch.no_grad():
            for phase,preweight in ARMS:
                norm.select_actor_matched_cast_rmsnorm(policy,preweight_bf16=preweight)
                rows=[]
                for case in segments:
                    ids=torch.tensor(case['prompt']+case['generated'],device='cuda',dtype=torch.long)
                    positions=torch.tensor(case['action_positions'],device='cuda',dtype=torch.long)
                    hidden=policy(ids[None]).squeeze(0)
                    scores=scoring.selected_logprobs(hidden,policy.lm_head,ids,positions,chunk_size=128,softcap=policy.config.final_logit_softcapping).tolist()
                    worst=sorted(range(len(scores)),key=lambda i:abs(scores[i]-case['server_scores'][i]),reverse=True)[:4]
                    row={'phase':phase,'segment_index':case['segment_index'],'native_request_id':case['native_request_id'],
                        'prompt_tokens':len(case['prompt']),'action_tokens':len(case['generated']),'learner_scores':scores,
                        'actor_raw_scores':case['server_scores'],'parity':cases.parity_metrics(scores,case['server_scores']),
                        'worst_actions':[{'action_index':i,'position':case['action_positions'][i],'token_id':case['generated'][i],
                            'actor':case['server_scores'][i],'learner':scores[i]} for i in worst]}
                    rows.append(row);atomic_new_json(output/f"rank_{rank}_{phase}_segment_{case['segment_index']}.json",{**metadata,**row})
                    del hidden,ids,positions
                phases[phase]={'segments':rows,'token_weighted_parity':cases.parity_metrics(
                    [v for r in rows for v in r['learner_scores']],[v for r in rows for v in r['actor_raw_scores']])}
        atomic_new_json(output/f'rank_{rank}_result.json',{**metadata,'status':'matched_cast_norm_two_case_world3_complete','phases':phases,
            'model_loads':1,'backbone_forwards':4,'elapsed_seconds':time.monotonic()-started,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank)})
    except Exception:
        atomic_new_json(output/f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40)});raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flag
        dist.destroy_process_group()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    if args.preflight_only:preflight(args.manifest)
    else:run(args.manifest)
