"""One bound real cold actor row through only the original tied BF16 head."""
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import actual_actor_learner_common_head_v1 as prior
import actual_actor_late_head_binding_v1 as binding

ROOT=prior.ROOT
IDENT='ACTORLATEHEADPROJECTIONV1'
UNIT='grpo-lab-actorlateheadprojectionv1.service'
OUT=ROOT/'grpo_workstation_lab/experiments'/IDENT
gate=FunctionType(prior.gate.__code__,{**prior.__dict__,'IDENT':IDENT,'UNIT':UNIT,'OUT':OUT})


def run():
    manifest=gate();evidence=binding.validate(manifest['actual_actor_evidence'],manifest['source_sha256'])
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    import qat_load_probe as identities
    from learner_suffix_discriminator_v2 import atomic_new_json
    proof=json.loads((ROOT/manifest['checkpoint_full_hash_proof']).read_text())
    stat=(prior.frozen.BASE/'model.safetensors').stat()
    if proof['actual_full_sha256']!='1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20' or (
        stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)!=tuple(proof[k] for k in ('device','inode','size_bytes','mtime_ns')):
        raise ValueError('Original fullmodel hash proof/stat differs')
    rank=int(os.environ['LOCAL_RANK']);expected=[identities.EXPECTED_GPUS[i] for i in manifest['resource_request']['physical_gpu_indices']]
    assertion=FunctionType(identities.assert_rank_gpu_identity.__code__,{**identities.__dict__,'EXPECTED_GPUS':expected})
    verify=FunctionType(identities.verify_rank_gpu.__code__,{**identities.__dict__,'EXPECTED_GPUS':expected,'assert_rank_gpu_identity':assertion})
    torch.cuda.set_device(rank);identity=verify(rank)
    if torch.cuda.device_count()!=3 or manifest['resource_request']['gpu_uuids']!=[r[1] for r in expected]:raise ValueError('Original exact3 GPU UUIDs required')
    metadata={'rank':rank,**identity,'worker_pid':os.getpid(),'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'],'source_sha256':manifest['source_sha256'],'optimizer_steps':0,'optimizer_admission':False,
        'model_tensor_keys_loaded':[prior.frozen.HEAD_KEY],'full_model_loaded':False,'checkpoint_full_hash_recomputed':False,
        'actual_actor_evidence':manifest['actual_actor_evidence'],'head_batch_rows':1,'allow_bf16_reduced_precision_reduction':False}
    atomic_new_json(OUT/f'rank_{rank}_started.json',metadata)
    started=time.monotonic();flag=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        with safe_open(prior.frozen.BASE/'model.safetensors',framework='pt',device=f'cuda:{rank}') as reader:weight=reader.get_tensor(prior.frozen.HEAD_KEY)
        if weight.shape!=(262144,5376) or weight.dtype!=torch.bfloat16:raise ValueError('Exact tied BF16 head required')
        record=json.loads(Path(evidence['record']['path']).read_text())
        row=torch.load(evidence['hidden']['path'],map_location='cpu',weights_only=True)['hidden_row'].to(device=rank)
        with torch.no_grad():result=prior.row_details(row,519,lambda states:F.linear(states,weight))
        actual={'raw_target_logit':record['pre_softcap_target_logit'],'softcapped_target_logit':record['post_softcap_target_logit'],
            'FP32_logsumexp':record['FP32_logsumexp'],'selected_raw_logprob':record['target_raw_logprob']}
        torch.cuda.synchronize(rank)
        atomic_new_json(OUT/f'rank_{rank}_result.json',{**metadata,'status':'actual_cold_late_actor_head_projection_complete',
            'target_token_id':519,'query_position':12115,'actual_actor_head':actual,'reprojected_head':result,
            'actor_reproduction_errors':{k:abs(result[k]-v) for k,v in actual.items()},
            'historical_actor_logprob':record['reference']['actor_raw_score'],'historical_learner_logprob':record['reference']['learner_score'],
            'elapsed_seconds':time.monotonic()-started,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'policy_numerical_qualified':False,'full_resident_weight_equivalence_verified':False,
            'scope':'One real cold-first-external actor519 hiddenrow through unchanged tiedBF16head/M1. No savedlearnerrow available for this latecase; no backbone/model reload or historicalhidden equality assumed.'})
    except Exception:
        atomic_new_json(OUT/f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40)});raise
    finally:torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flag


if __name__=='__main__':run()
