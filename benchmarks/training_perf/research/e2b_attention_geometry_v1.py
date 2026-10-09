"""Root-queued, model-free local256/global512 multiquery FW/VJP diagnostic."""
import argparse
import json
import os
from pathlib import Path
import signal
import time


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    from e2b_actor_density_v1 import inherited_leases,UUIDS,sha,write
    inherited_leases((2,));plan=json.loads(args.plan.read_text())
    assert os.environ['CUDA_VISIBLE_DEVICES']==UUIDS[2] and len(os.sched_getaffinity(0))==4
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest,path
    args.output.mkdir(exist_ok=True);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *unused:(_ for _ in ()).throw(RuntimeError('50s geometry budget')))
    signal.setitimer(signal.ITIMER_REAL,50)
    import torch
    from safetensors.torch import save_file
    from types import SimpleNamespace
    from transformers.models.gemma4.modeling_gemma4 import eager_attention_forward
    from e2b_attention_candidate_v1_integration import attention_forward
    from e2b_attention_candidate_v1_math import assess
    from e2b_attention_geometry_v1_math import operands,reference
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(3.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    flags=((torch.backends.cuda.matmul,'allow_tf32'),(torch.backends.cudnn,'allow_tf32'),
        (torch.backends.cuda.matmul,'allow_fp16_reduced_precision_reduction'),
        (torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction'))
    original=[getattr(owner,key) for owner,key in flags]
    assert original==plan['precision_flags']==[False,True,True,True]
    assert torch.version.git_version==plan['torch_git_version'] and list(torch.cuda.get_device_capability(0))==[8,9]
    record={'schema':'e2b_attention_geometry_v1','status':'starting','physical_gpu':2,'UUID':UUIDS[2],
        'SM':[8,9],'CPU_affinity':sorted(os.sched_getaffinity(0)),'plan_sha256':sha(args.plan),
        'torch_git_version':torch.version.git_version,'precision_flags':original,'cases':{},
        'synthetic_operands':True,'full_model_loaded':False,'optimizer_steps':0,
        'training_quality':'UNMEASURED','wholecycle_admission':False,'performance_claim':False}
    saved={};cases={}
    try:
        # Freeze deterministic SAME-input FP64 references before any GPU result.
        for geometry in plan['geometries']:
            name=geometry['name'];q,k,v,g,mask=operands(geometry['head_dim'],geometry['window'])
            refs,magnitudes,bounds=reference(q,k,v,g,mask);cases[name]=(q,k,v,g,mask,refs,magnitudes,bounds)
            for key,value in {'Q16':q,'K16':k,'V16':v,'gO16':g,'mask16':mask}.items():saved[name+'.'+key]=value
            for prefix,values in zip(('reference.','magnitude.','bound.'),(refs,magnitudes,bounds)):
                for key,value in values.items():saved[name+'.'+prefix+key]=value.contiguous()
        reference_path=args.output/'geometry-input-reference.safetensors';save_file(saved,str(reference_path))
        record.update(reference=str(reference_path),reference_sha256=sha(reference_path),
            reference_frozen_before_GPU_outputs=True,reference_seconds=time.monotonic()-began)
        outputs={}
        for geometry in plan['geometries']:
            name=geometry['name'];q,k,v,g,mask,refs,magnitudes,bounds=cases[name]
            module=SimpleNamespace(num_key_value_groups=8,head_dim=geometry['head_dim'],training=False,layer_idx=geometry['layer_idx'])
            stage={'geometry':geometry,'variants':{}};record['cases'][name]=stage
            for variant,function in (('native_BF16_eager',eager_attention_forward),('current_FP32_attention',attention_forward)):
                qq,kk,vv=[x.to('cuda').detach().requires_grad_() for x in (q,k,v)]
                mm=mask.to('cuda')[None,None];gg=g.to('cuda')
                y,_=function(module,qq[None],kk[None],vv[None],mm,scaling=1.,dropout=0.,
                    sliding_window=geometry['window'],softcap=None)
                y=y.transpose(1,2).squeeze(0)
                gradients=torch.autograd.grad(y,(qq,kk,vv),gg);torch.cuda.synchronize()
                actual={key:value.detach().cpu().contiguous() for key,value in zip(('Y','gQ','gK','gV'),(y,*gradients))}
                for key,value in actual.items():outputs[name+'.'+variant+'.'+key]=value
                metrics={key:assess(value,refs[key],magnitudes[key],bounds[key]) for key,value in actual.items()}
                stage['variants'][variant]={'metrics':metrics,
                    'all_signals_strict_pass':all(m['strict_original_pass'] for m in metrics.values()),
                    'all_signals_cancellation_aware_pass':all(m['cancellation_aware_pass'] for m in metrics.values())}
                assert [getattr(owner,key) for owner,key in flags]==original
                del qq,kk,vv,mm,gg,y,gradients,actual
        proof_path=args.output/'geometry-outputs.safetensors';save_file(outputs,str(proof_path))
        record.update(status='geometry_components_assessed',outputs=str(proof_path),outputs_sha256=sha(proof_path))
    except Exception as error:record.update(status='failed',error=type(error).__name__+': '+str(error));raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        record.update(worker_seconds=time.monotonic()-began,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            precision_flags_restored=[getattr(owner,key) for owner,key in flags]==original)
        write(args.output/'attention-geometry.json',record)
        assert record['peak_reserved_bytes']<=4*2**30


if __name__=='__main__':main()
