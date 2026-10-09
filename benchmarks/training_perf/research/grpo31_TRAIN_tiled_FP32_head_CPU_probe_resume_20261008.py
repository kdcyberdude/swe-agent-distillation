"""CPU-only actual tiled custom Function and original checkpoint positive witness."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OPERATION=HERE/'grpo31_TRAIN_tiled_FP32_head_operation_resume_20261008.py'
ORIGINAL=ROOT/'benchmarks/resum_training.py'
ORIGINAL_SHA='09a7985c4034309116c53cead0fef7378fa3d4500ba41422133e5d4bf7de4fb7'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def execute(output):
    if output.exists() or output.parent!=HERE or sorted(os.sched_getaffinity(0))!=[45]:
        raise ValueError('Fresh output and CPU45 required')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='': raise ValueError('Empty CUDA required')
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    began=time.monotonic()
    result=dict(schema='grpo31_tiled_FP32_head_actual_CPU_positive_v1',status='FAILED',
      declared_cost=dict(CPU=[45],math_threads=1,hard_AS_bytes=4*1024**3,
        monitored_max_RSS_bytes=1024**3,external_timeout_seconds=120),
      original_selected_logprobs_sha256=ORIGINAL_SHA,operation_source_sha256=sha(OPERATION),
      actual_operand_scope='Deterministic CPU toy represented BF16 operands; no 31B qualification.',
      prospective_tolerances=dict(relative_L2=.005,cosine_min=.99998,selected_logprob_abs_nats=.02),
      GPU_kernels=0,model_loads=0,rollouts=0,optimizer_steps=0)
    try:
        if sha(ORIGINAL)!=ORIGINAL_SHA: raise ValueError('Original selected_logprobs source changed')
        import torch
        sys.path.insert(0,str(ROOT/'benchmarks'))
        from resum_training import selected_logprobs
        from grpo31_TRAIN_tiled_FP32_head_operation_resume_20261008 import make_head
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
        torch.manual_seed(20261008)
        hidden=(torch.randn(7,12)*.3).to(torch.bfloat16)
        weight=(torch.randn(17,12)*.2).to(torch.bfloat16)
        targets=torch.tensor([3,5,7,9,11,13,15],dtype=torch.long)
        ids=torch.cat((torch.zeros(1,dtype=torch.long),targets));positions=torch.arange(1,8)
        incoming=torch.tensor([.375,.5,.625,.75,.875,1.,1.125],dtype=torch.float32)
        reference_hidden=hidden.double().requires_grad_(True)
        ideal_pre=reference_hidden@weight.double().t()
        ideal_logits=torch.tanh(ideal_pre/30.)*30.
        ideal_score=torch.log_softmax(ideal_logits,dim=-1).gather(1,targets[:,None]).squeeze(1)
        ideal_gradient,=torch.autograd.grad(ideal_score,reference_hidden,incoming.double())
        pointer=weight.untyped_storage().data_ptr();version=weight._version
        reports=[]
        for variant in ('whole_FP32_control','tiled_FP32_candidate'):
            h=hidden.clone().requires_grad_(True);trace=[];calls=[]
            if variant=='whole_FP32_control':
                fp32_weight=weight.float()
                def head(states):
                    calls.append(dict(dtype=str(states.dtype),rows=states.shape[0]))
                    with torch.autocast(device_type='cpu',enabled=False):
                        return torch.nn.functional.linear(states.float(),fp32_weight)
            else:
                exact_head=make_head(torch,weight,vocabulary_tile=5,trace=trace.append)
                def head(states):
                    calls.append(dict(dtype=str(states.dtype),rows=states.shape[0]))
                    return exact_head(states)
            # Ambient BF16 autocast is deliberately present: the head owns
            # FP32 matmul precision and the unchanged objective owns its graph.
            with torch.autocast(device_type='cpu',dtype=torch.bfloat16):
                score=selected_logprobs(h,head,ids,positions,chunk_size=4,softcap=30.)
                gradient,=torch.autograd.grad(score,h,incoming)
            actual=gradient.double();delta=actual-ideal_gradient
            l2=float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(ideal_gradient))
            cosine=float(torch.sum(actual*ideal_gradient)/(torch.linalg.vector_norm(actual)*torch.linalg.vector_norm(ideal_gradient)))
            scalar=float((score.double()-ideal_score.detach()).abs().max())
            if not (l2<=.005 and cosine>=.99998 and scalar<=.02
                and score.dtype==torch.float32 and gradient.dtype==torch.bfloat16
                and bool(torch.isfinite(gradient).all()) and bool(gradient.abs().sum()>0)
                and len(calls)==4 and all(tensor.device.type=='cpu' for tensor in (h,weight,score,gradient))):
                raise ValueError('Actual original-checkpoint CPU positive numerical/dtype contract failed')
            if variant=='tiled_FP32_candidate':
                forwards=[item for item in trace if item['phase']=='forward']
                backwards=[item for item in trace if item['phase']=='backward']
                if not (len(forwards)==4 and len(backwards)==2
                  and all(item['saved_weight_storage']==pointer for item in trace)
                  and all(item['saved_FP32_weight_tiles']==0 and item['output_dtype']=='torch.float32' for item in forwards)
                  and all(item['accumulation_dtype']==item['returned_gradient_dtype']=='torch.float32'
                          and item['weight_gradient'] is None for item in backwards)):
                    raise ValueError('Actual saved BF16 alias/FP32 accumulation/recompute contract failed')
            reports.append(dict(variant=variant,relative_L2=l2,cosine=cosine,
                selected_logprob_max_abs_nats=scalar,actual_original_head_calls=len(calls),
                incoming_nonzero=True,final_input_gradient_dtype=str(gradient.dtype),trace=trace))
        if weight.untyped_storage().data_ptr()!=pointer or weight._version!=version:
            raise ValueError('Frozen represented weight was changed')
        trainable=weight.clone().requires_grad_(True)
        try: make_head(torch,trainable,vocabulary_tile=5)
        except ValueError: trainable_weight_rejected=True
        else: raise ValueError('Trainable weight must be rejected')
        result.update(status='PASS',variants=reports,trainable_weight_rejected=trainable_weight_rejected,
          represented_BF16_inputs=True,partial_last_vocabulary_tile_executed=True,
          ambient_BF16_autocast_preserved_FP32_head=True,original_checkpoint_called=True,
          original_objective_source_unchanged=True,torch_version=torch.__version__,
          all_math_tensor_devices='cpu',full_policy_native_derivative_qualified=False,
          actual31B_head_operand_qualified=False,actual32768_backward_fit_qualified=False,quality_qualified=False)
    except BaseException as error: result['first_error']=type(error).__name__+': '+str(error)
    result.update(elapsed_seconds=time.monotonic()-began,CPU_affinity=sorted(os.sched_getaffinity(0)),
      current_process_status=Path('/proc/self/status').read_text(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    with output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=result['status'],output=str(output),sha256=sha(output))))
    return 0 if result['status']=='PASS' else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('DEFAULT_OFF');return 0
    if args.output is None:raise ValueError('Explicit output required')
    return execute(args.output.resolve())


if __name__=='__main__':raise SystemExit(main())
