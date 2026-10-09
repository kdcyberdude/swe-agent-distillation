"""One new cast-before-repeat FW/VJP on unchanged V1 geometry proof inputs."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

ARITHMETIC = 'default_BF16_body_FP32_attention_sharedKV_reduction_FP32_head_stable_selected_VJP_v2'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    from e2b_actor_density_v1 import inherited_leases,UUIDS,sha,write
    inherited_leases((2,));plan=json.loads(args.plan.read_text())
    assert os.environ['CUDA_VISIBLE_DEVICES']==UUIDS[2] and len(os.sched_getaffinity(0))==4
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest,path
    assert plan['arithmetic_mode']==ARITHMETIC
    args.output.mkdir(exist_ok=True);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *unused:(_ for _ in ()).throw(RuntimeError('50s geometry budget')))
    signal.setitimer(signal.ITIMER_REAL,50)
    import torch
    from safetensors.torch import load_file,save_file
    from types import SimpleNamespace
    from e2b_attention_candidate_v2_integration import attention_forward
    from e2b_attention_candidate_v1_math import assess
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(3.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    flags=((torch.backends.cuda.matmul,'allow_tf32'),(torch.backends.cudnn,'allow_tf32'),
        (torch.backends.cuda.matmul,'allow_fp16_reduced_precision_reduction'),
        (torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction'))
    original=[getattr(owner,key) for owner,key in flags]
    assert original==plan['precision_flags']==[False,True,True,True]
    assert torch.version.git_version==plan['torch_git_version'] and list(torch.cuda.get_device_capability(0))==[8,9]
    old=plan['prior'];inputs=load_file(old['reference']['path'],device='cpu')
    old_outputs=load_file(old['outputs']['path'],device='cpu')
    record={'schema':'e2b_attention_geometry_v2','status':'starting','arithmetic_mode':ARITHMETIC,
        'physical_gpu':2,'UUID':UUIDS[2],'SM':[8,9],'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'plan_sha256':sha(args.plan),'torch_git_version':torch.version.git_version,'precision_flags':original,
        'prior':old,'cases':{},'synthetic_operands':True,'full_model_loaded':False,'optimizer_steps':0,
        'training_quality':'UNMEASURED','wholecycle_admission':False,'performance_claim':False,
        'references_recomputed_on_GPU':False,'baseline_GPU_replayed':False}
    outputs={}
    try:
        for geometry in plan['geometries']:
            name=geometry['name'];q,k,v,g,mask=[inputs[name+'.'+key] for key in ('Q16','K16','V16','gO16','mask16')]
            qq,kk,vv=[x.to('cuda').detach().requires_grad_() for x in (q,k,v)]
            mm=mask.to('cuda')[None,None];gg=g.to('cuda')
            module=SimpleNamespace(num_key_value_groups=8,head_dim=geometry['head_dim'],training=False,layer_idx=geometry['layer_idx'])
            y,_=attention_forward(module,qq[None],kk[None],vv[None],mm,scaling=1.,dropout=0.,
                sliding_window=geometry['window'],softcap=None)
            y=y.transpose(1,2).squeeze(0)
            gradients=torch.autograd.grad(y,(qq,kk,vv),gg);torch.cuda.synchronize()
            actual={key:value.detach().cpu().contiguous() for key,value in zip(('Y','gQ','gK','gV'),(y,*gradients))}
            metrics={key:assess(value,inputs[name+'.reference.'+key],inputs[name+'.magnitude.'+key],
                inputs[name+'.bound.'+key]) for key,value in actual.items()}
            differences={key:int((value.view(torch.uint8)!=old_outputs[name+'.current_FP32_attention.'+key].view(torch.uint8)).sum())
                for key,value in actual.items()}
            record['cases'][name]={'geometry':geometry,'metrics':metrics,
                'all_signals_strict_pass':all(m['strict_original_pass'] for m in metrics.values()),
                'all_signals_cancellation_aware_pass':all(m['cancellation_aware_pass'] for m in metrics.values()),
                'unequal_bytes_vs_retained_current_FP32':differences}
            for key,value in actual.items():outputs[name+'.'+key]=value
            assert [getattr(owner,key) for owner,key in flags]==original
            del qq,kk,vv,mm,gg,y,gradients,actual
        proof=args.output/'geometry-candidate-outputs.safetensors';save_file(outputs,str(proof))
        record.update(status='geometry_components_assessed',outputs=str(proof),outputs_sha256=sha(proof),
            component_supported=all(c['all_signals_cancellation_aware_pass'] for c in record['cases'].values()))
    except Exception as error:record.update(status='failed',error=type(error).__name__+': '+str(error));raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        record.update(worker_seconds=time.monotonic()-began,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            precision_flags_restored=[getattr(owner,key) for owner,key in flags]==original)
        write(args.output/'attention-geometry.json',record)
        assert record['peak_reserved_bytes']<=4*2**30


if __name__=='__main__':main()
