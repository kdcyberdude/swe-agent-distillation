"""One load: factory17 versus native unweighted V rsqrt, genuine fresh cases0/13."""
from datetime import timedelta
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import matched_cast_episode00_world3_v1 as prior
import qat_actor_matched_cast_v_rsqrt_v1 as norm
import qat_bf16_recomputed_policy_v18 as factory18

ROOT,LAB=prior.ROOT,prior.LAB
IDENT='MATCHEDCASTNORMTWOCASEWORLD3V3'
UNIT='grpo-lab-matchedcastnormtwocaseworld3v3.service'
require,digest,read_json=prior.require,prior.digest,prior.read_json
cases,binding=prior.cases,prior.binding
_base_preflight=FunctionType(prior.preflight.__code__,{**prior.__dict__,'IDENT':IDENT,'UNIT':UNIT,'__file__':__file__})
ARMS=(('actor93_weighted361_only',False),('actor93_all421_native_rsqrt',True))


def preflight(path):
    manifest,evidence,segments=_base_preflight(path)
    require(manifest.get('norm_arms')==[name for name,_ in ARMS] and manifest.get('segment_indices')==[0,13],
        'Only weighted361 baseline vs all421native norms/two genuine cases required')
    for source in (norm.__file__,factory18.__file__):cases.pinned(source,manifest['source_sha256'])
    require(manifest.get('policy_overlay_factory')=='qat_bf16_recomputed_policy_v18','Exact factory18 overlay required')
    require(len(manifest.get('baseline_references',[]))==3,'Exact all3 V2 baseline references required')
    for rank,spec in enumerate(manifest['baseline_references']):
        reference=read_json(cases.pinned(spec['path'],manifest['source_sha256']))
        require(digest(spec['path'])==spec['sha256'] and reference['rank']==rank
            and reference['status']=='matched_cast_norm_two_case_world3_complete'
            and reference['allow_bf16_reduced_precision_reduction'] is False
            and reference['head_chunk_size']==128,'Immutable matching V2 references differ')
    require(manifest['source_sha256'].get(str(Path(norm.__file__).resolve().relative_to(ROOT)))==digest(norm.__file__),
        'New unweighted V RMS source missing')
    return manifest,evidence,[segments[i] for i in (0,13)]


def make_policy(base):
    return norm.set_actor_v_rsqrt_phase(factory18.make_policy(base),False)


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
        'scope':'Two genuine fresh93 cases0/13, all216+35actions. Factory17 weighted361 BF16 casts fixed; only unweighted60 V pow vs native rsqrt varies. Unchanged RoPE/attention/MLP/residuals/head/loader. Save selected learner head rows44/7 per arm. One model load; no optimizer/fullK6 admission.'}
    atomic_new_json(output/f'rank_{rank}_started.json',metadata)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        policy=make_policy(original.BASE);policy,_=controls.loader.init_policy(policy,original.BASE);policy.eval()
        atomic_new_json(output/f'rank_{rank}_model_loaded.json',{**metadata,'elapsed_seconds':time.monotonic()-started})
        phases={}
        with torch.no_grad():
            for phase,preweight in ARMS:
                norm.set_actor_v_rsqrt_phase(policy,preweight)
                rows=[];captured=[]
                for case in segments:
                    ids=torch.tensor(case['prompt']+case['generated'],device='cuda',dtype=torch.long)
                    positions=torch.tensor(case['action_positions'],device='cuda',dtype=torch.long)
                    hidden=policy(ids[None]).squeeze(0)
                    scores=scoring.selected_logprobs(hidden,policy.lm_head,ids,positions,chunk_size=128,softcap=policy.config.final_logit_softcapping).tolist()
                    chosen={0:44,13:7}[case['segment_index']]
                    headrow=hidden[case['action_positions'][chosen]-1:case['action_positions'][chosen]]
                    raw=policy.lm_head(headrow);capped=(raw/policy.config.final_logit_softcapping).tanh()*policy.config.final_logit_softcapping
                    target=case['generated'][chosen];lse=torch.logsumexp(capped.float(),-1).item()
                    selected_head={'action_index':chosen,'position':case['action_positions'][chosen],'token_id':target,
                        'raw_target_logit':raw[0,target].item(),'post_softcap_target_logit':capped[0,target].item(),
                        'FP32_logsumexp':lse,'M1_selected_density':torch.log_softmax(capped.float(),-1)[0,target].item(),
                        'head128_selected_density':scores[chosen]}
                    require(abs(selected_head['M1_selected_density']-scores[chosen])<2e-5,'Selected head geometry differs')
                    if rank==0:captured.append({'segment_index':case['segment_index'],'head_row':headrow.detach().to('cpu',copy=True).squeeze(0),**selected_head})
                    del headrow,raw,capped
                    worst=sorted(range(len(scores)),key=lambda i:abs(scores[i]-case['server_scores'][i]),reverse=True)[:4]
                    row={'phase':phase,'segment_index':case['segment_index'],'native_request_id':case['native_request_id'],
                        'prompt_tokens':len(case['prompt']),'action_tokens':len(case['generated']),'learner_scores':scores,
                        'actor_raw_scores':case['server_scores'],'parity':cases.parity_metrics(scores,case['server_scores']),
                        'selected_action_head':selected_head,'worst_actions':[{'action_index':i,'position':case['action_positions'][i],'token_id':case['generated'][i],
                            'actor':case['server_scores'][i],'learner':scores[i]} for i in worst]}
                    rows.append(row);atomic_new_json(output/f"rank_{rank}_{phase}_segment_{case['segment_index']}.json",{**metadata,**row})
                    del hidden,ids,positions
                if phase=='actor93_weighted361_only':
                    reference=read_json(manifest['baseline_references'][rank]['path'])
                    require([r['learner_scores'] for r in rows]==[r['learner_scores'] for r in reference['phases']['actor93_preweight_BF16']['segments']],
                        'Weighted361 baseline must reproduce matching actual V2 all251 scores exactly')
                tensor_path=output/f'rank_0_{phase}_selected_two_head_rows.pt'
                if rank==0:
                    with tensor_path.open('xb') as stream:torch.save({'head_rows':torch.stack([r.pop('head_row') for r in captured]),'rows':captured},stream)
                    require(tensor_path.stat().st_size<25*1024,'Only two compact learner head rows allowed')
                phases[phase]={'segments':rows,'token_weighted_parity':cases.parity_metrics(
                    [v for r in rows for v in r['learner_scores']],[v for r in rows for v in r['actor_raw_scores']]),
                    'selected_head_rows_path':str(tensor_path) if rank==0 else None,'selected_head_rows_sha256':digest(tensor_path) if rank==0 else None}
        atomic_new_json(output/f'rank_{rank}_result.json',{**metadata,'status':'matched_cast_norm_two_case_world3_v3_complete','phases':phases,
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
