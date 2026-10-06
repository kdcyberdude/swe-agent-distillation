"""Literal actor93 width5376 weighted norm endpoints versus Torch mean."""
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType, SimpleNamespace

import actor_compiled_qknorm_rope_cuda_v1 as previous

ROOT=previous.ROOT
IDENT='ACTOR93DECODERNORMREDUCTIONGPU1'
UNIT='grpo-lab-actor93decodernormreductiongpu1.service'
OUT=ROOT/'grpo_workstation_lab/experiments'/IDENT
gate=FunctionType(previous.gate.__code__,{**previous.__dict__,'IDENT':IDENT,'UNIT':UNIT,'OUT':OUT})
WIDTH=5376


def formulas(attention,mlp,residual,w_attention,w_pre,w_mlp,w_next,scalar):
    from qat_actor_matched_cast_rmsnorm_v1 import preweight_round
    normalize=lambda x,w:preweight_round(SimpleNamespace(weight=w,eps=1e-6),x)
    a=normalize(attention,w_attention)
    joined=residual+a
    pre=normalize(joined,w_pre)
    layer=(joined+normalize(mlp,w_mlp))*scalar
    return pre,layer,normalize(layer,w_next)


def run():
    manifest=gate()
    import torch
    import qat_load_probe as identities
    from learner_suffix_discriminator_v2 import atomic_new_json
    expected=[identities.EXPECTED_GPUS[index] for index in (0,1,5)]
    assertion=FunctionType(identities.assert_rank_gpu_identity.__code__,{**identities.__dict__,'EXPECTED_GPUS':expected})
    verify=FunctionType(identities.verify_rank_gpu.__code__,{**identities.__dict__,'EXPECTED_GPUS':expected,'assert_rank_gpu_identity':assertion})
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);identity=verify(rank)
    if torch.cuda.device_count()!=3 or manifest['resource_request']['gpu_uuids']!=[row[1] for row in expected]:
        raise RuntimeError('Exact root-issued5090 mapping required')
    metadata={'rank':rank,**identity,'worker_pid':os.getpid(),
        'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'],'source_sha256':manifest['source_sha256'],
        'model_weights_read':False,'full_model_loaded':False,'optimizer_steps':0,'optimizer_admission':False,
        'policy_numerical_qualified':False,'scope':'Actual93 literal kernel0/2; synthetic decoder activations/weights plus real saved final-head rows as stress inputs. These head rows are not actor decoder pre-norm activations. No policy fix or fullmodel claim.',
        'launch':{'XBLOCK':1,'R0_BLOCK':1024,'num_warps':8,'enable_fp_fusion':False}}
    atomic_new_json(OUT/f'rank_{rank}_started.json',metadata);started=time.monotonic()
    try:
        from actor93_triton_red_fused_add_rms_norm_0_kernel_v1 import triton_red_fused_add_rms_norm_0 as kernel0
        from actor93_triton_red_fused_add_mul_rms_norm_2_kernel_v1 import triton_red_fused_add_mul_rms_norm_2 as kernel2
        with torch.no_grad():
            torch.manual_seed(931+rank)
            a,m,r=[torch.randn(129,WIDTH,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
            stress=torch.load(manifest['learner_head_rows']['path'],map_location='cpu',weights_only=True)['head_rows'].to('cuda')
            if tuple(stress.shape)!=(2,WIDTH) or stress.dtype!=torch.bfloat16:raise RuntimeError('Exact two V3 learner stress rows required')
            a=torch.cat((a,stress)).contiguous();m=torch.cat((m,stress)).contiguous();r=torch.cat((r,stress)).contiguous();rows=len(a)
            w_a,w_pre,w_m,w_next=[(1+.125*torch.randn(WIDTH,device='cuda')).to(torch.bfloat16) for _ in range(4)]
            scalar=torch.ones(1,device='cuda',dtype=torch.bfloat16)
            torch_pre,torch_layer,torch_next=formulas(a,m,r,w_a,w_pre,w_m,w_next,scalar)
            native_a_sum=torch.empty(rows,device='cuda');native_pre=torch.empty_like(a)
            kernel0[(rows,)](a,w_a,r,w_pre,native_a_sum,native_pre,rows,WIDTH,
                XBLOCK=1,R0_BLOCK=1024,num_warps=8,enable_fp_fusion=False)
            torch_a_sum=a.float().square().sum(-1).contiguous();forms=[]
            for label,a_sum in (('native_kernel0_sum',native_a_sum),('Torch_attention_sum_control',torch_a_sum)):
                layer=torch.empty_like(a);following=torch.empty_like(a)
                kernel2[(rows,)](layer,m,w_m,a,a_sum,w_a,r,scalar,w_next,following,rows,WIDTH,
                    XBLOCK=1,R0_BLOCK=1024,num_warps=8,enable_fp_fusion=False)
                forms.append({'form':label,'literal_layer_vs_Torch':previous.compare(layer,torch_layer),
                    'literal_next_norm_vs_Torch':previous.compare(following,torch_next),
                    'final_head_stress_layer_vs_Torch':previous.compare(layer[-2:],torch_layer[-2:]),
                    'final_head_stress_next_norm_vs_Torch':previous.compare(following[-2:],torch_next[-2:])})
            torch.cuda.synchronize(rank)
        atomic_new_json(OUT/f'rank_{rank}_result.json',{**metadata,'status':'actor93_decoder_norm_reduction_primitive_complete',
            'input_shape':[rows,WIDTH],'literal_attention_sum_vs_Torch':previous.compare(native_a_sum,torch_a_sum),
            'literal_preFF_norm_vs_Torch':previous.compare(native_pre,torch_pre),
            'final_head_stress_preFF_norm_vs_Torch':previous.compare(native_pre[-2:],torch_pre[-2:]),
            'forms':forms,'elapsed_seconds':time.monotonic()-started,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'unchanged_policy_score_thresholds':{'mean_abs':.02,'max_abs':.1}})
    except Exception:
        atomic_new_json(OUT/f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40)});raise


if __name__=='__main__':run()
