"""Actual actor and saved learner rows through one unchanged tied BF16 head."""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import genuine_outlier_common_head_5090_v1 as frozen
import actual_actor_head_rows_binding_v1 as binding

ROOT=frozen.ROOT
IDENT='ACTORLEARNERCOMMONHEADV1'
UNIT='grpo-lab-actorlearnercommonheadv1.service'
OUT=ROOT/'grpo_workstation_lab/experiments'/IDENT


def gate():
    manifest=json.loads((OUT/'manifest.json').read_text())
    indices=tuple(manifest['resource_request']['physical_gpu_indices'])
    if indices not in ((2,3,4),(0,1,5)):raise ValueError('Exact campaign GPU triplet required')
    code=frozen.controls.gate.__code__.replace(co_consts=tuple(
        ','.join(map(str,indices)) if value=='0,1,5' else indices if value==(0,1,5) else value
        for value in frozen.controls.gate.__code__.co_consts))
    admitted=FunctionType(code,{**frozen.controls.__dict__,'IDENT':IDENT,'UNIT':UNIT,'OUT':OUT})()
    if admitted.get('optimizer_admission') is not False:raise ValueError('Head-only diagnostic, no optimizer admission')
    return admitted


def row_details(row,target,head):
    import torch
    raw=head(row)
    capped=torch.tanh(raw/30.)*30.
    values=capped.float()[0]
    if not torch.isfinite(values).all():raise ValueError('Head values nonfinite')
    return {'raw_target_logit':float(raw[0,target].float()),'softcapped_target_logit':float(values[target]),
        'FP32_logsumexp':float(torch.logsumexp(values,dim=-1)),
        'selected_raw_logprob':float(torch.log_softmax(values,dim=-1)[target]),
        'raw_dtype':str(raw.dtype),'postcap_dtype':str(capped.dtype),'head_batch_rows':1}


def run():
    manifest=gate();evidence=binding.validate(manifest['actual_actor_evidence'],manifest['source_sha256'])
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    import qat_load_probe as identities
    from learner_suffix_discriminator_v2 import atomic_new_json
    proof=json.loads((ROOT/manifest['checkpoint_full_hash_proof']).read_text())
    stat=(frozen.BASE/'model.safetensors').stat()
    if proof['actual_full_sha256']!='1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20' or (
        stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)!=tuple(proof[k] for k in ('device','inode','size_bytes','mtime_ns')):
        raise ValueError('Fullmodel existing hash proof/stat changed')
    rank=int(os.environ['LOCAL_RANK']);expected=[identities.EXPECTED_GPUS[i] for i in manifest['resource_request']['physical_gpu_indices']]
    assertion=FunctionType(identities.assert_rank_gpu_identity.__code__,{**identities.__dict__,'EXPECTED_GPUS':expected})
    verify=FunctionType(identities.verify_rank_gpu.__code__,{**identities.__dict__,'EXPECTED_GPUS':expected,'assert_rank_gpu_identity':assertion})
    torch.cuda.set_device(rank);identity=verify(rank)
    if torch.cuda.device_count()!=3 or manifest['resource_request']['gpu_uuids']!=[row[1] for row in expected]:raise ValueError('Exact GPU UUID binding differs')
    metadata={'rank':rank,**identity,'worker_pid':os.getpid(),'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'],'source_sha256':manifest['source_sha256'],'optimizer_steps':0,'optimizer_admission':False,
        'full_model_loaded':False,'checkpoint_full_hash_recomputed':False,'model_tensor_keys_loaded':[frozen.HEAD_KEY],
        'actual_actor_evidence':manifest['actual_actor_evidence'],'head_batch_rows':1,'allow_bf16_reduced_precision_reduction':False}
    atomic_new_json(OUT/f'rank_{rank}_started.json',metadata);started=time.monotonic()
    original=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        with safe_open(frozen.BASE/'model.safetensors',framework='pt',device=f'cuda:{rank}') as reader:weight=reader.get_tensor(frozen.HEAD_KEY)
        if weight.shape!=(262144,5376) or weight.dtype!=torch.bfloat16:raise ValueError('Original tied BF16 head tensor differs')
        learner=torch.load(evidence['learner_rows']['path'],map_location='cpu',weights_only=True)
        comparisons=[]
        with torch.no_grad():
            for capture in evidence['captures']:
                record=json.loads(Path(capture['record']['path']).read_text())
                actor=torch.load(capture['hidden']['path'],map_location='cpu',weights_only=True)['hidden_row']
                learned=learner['head_rows'][capture['learner_row_index']:capture['learner_row_index']+1]
                delta=(actor.float()-learned.float()).abs()
                head=lambda states:F.linear(states,weight)
                actual=row_details(actor.to(device=rank),record['target_token_id'],head)
                replay=row_details(learned.to(device=rank),record['target_token_id'],head)
                original_actor={'raw_target_logit':record['pre_softcap_target_logit'],'softcapped_target_logit':record['post_softcap_target_logit'],
                    'FP32_logsumexp':record['FP32_logsumexp'],'selected_raw_logprob':record['target_raw_logprob']}
                comparisons.append({'action_index':capture['action_index'],'target_token_id':record['target_token_id'],
                    'query_position':record['query_position'],'actor_actual_head':original_actor,'same_head_actor_row':actual,'same_head_learner_row':replay,
                    'actor_reproduction_errors':{k:abs(actual[k]-v) for k,v in original_actor.items()},
                    'learner_historical_density_error':abs(replay['selected_raw_logprob']-capture['historical_learner_score']),
                    'actual_actor_vs_historical_density_error':capture['actual_vs_historical_target_density'],
                    'same_head_actor_vs_learner_density_error':abs(actual['selected_raw_logprob']-replay['selected_raw_logprob']),
                    'hidden_difference':{'exact_equal':torch.equal(actor,learned),'changed_values':int(torch.count_nonzero(delta)),
                        'total_values':delta.numel(),'max_abs':float(delta.max()),'mean_abs':float(delta.mean())}})
            torch.cuda.synchronize(rank)
        atomic_new_json(OUT/f'rank_{rank}_result.json',{**metadata,'status':'actual_actor_learner_common_head_comparison_complete',
            'comparisons':comparisons,'elapsed_seconds':time.monotonic()-started,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'full_resident_weight_equivalence_verified':False,'policy_numerical_qualified':False,
            'scope':'Real bound actor rows and saved learnerrows through only one checkpoint tiedBF16head/M1. Actual actor head scalars tested directly; no hidden or full resident-weight equality assumed.'})
    except Exception:
        atomic_new_json(OUT/f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40)});raise
    finally:torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=original


if __name__=='__main__':run()
