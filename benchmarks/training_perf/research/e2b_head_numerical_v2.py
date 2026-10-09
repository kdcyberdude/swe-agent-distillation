"""Actual represented native BF16 head operands: head-only FP64 accuracy probe.

No actor, training or change to the failed HTTP density gate. Unsupported
FP32-output autograd exits before full model loading.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


def tensor_sha(tensor):
    digest=hashlib.sha256();data=tensor.detach().contiguous().view(-1).view(__import__('torch').uint8)
    for block in data.split(2**24):digest.update(block.cpu().numpy().tobytes())
    return digest.hexdigest()


def metric(actual,reference,*,gradient=False):
    import torch
    actual=actual.double();error=(actual-reference).abs();flat=error.flatten()
    result={'mean_abs_error':flat.mean().item(),'max_abs_error':flat.max().item(),
        'error_percentiles':{str(p):torch.quantile(flat,p).item() for p in (.5,.95,.99,.999)},
        'largest_coordinate':list(torch.unravel_index(error.argmax(),error.shape)[i].item() for i in range(error.ndim)),
        'reference_RMS':reference.square().mean().sqrt().item(),'actual_RMS':actual.square().mean().sqrt().item()}
    if gradient:
        norm=reference.norm().item();row_rms=reference.square().mean(-1).sqrt();rmse=(actual-reference).square().mean(-1).sqrt()
        bound=.02*row_rms+1e-7*reference.square().mean().sqrt()
        result.update(relative_L2=(actual-reference).norm().item()/norm if norm else None,
            cosine=(actual.flatten()@reference.flatten()/(actual.norm()*reference.norm())).item() if norm and actual.norm() else None,
            per_row_RMSE=rmse.tolist(),per_row_reference_RMS=row_rms.tolist(),per_row_bound=bound.tolist(),
            violating_rows=torch.nonzero(rmse>bound).flatten().tolist())
        result['passed']=norm>0 and result['relative_L2']<=.01 and not result['violating_rows']
    else:result['passed']=result['mean_abs_error']<=.001 and result['max_abs_error']<=.005
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=json.loads(args.plan.read_text());args.output.mkdir(exist_ok=True)
    old=module(HERE/'e2b_actor_density_v1.py','_head_original_contract')
    for path,digest in plan['source_sha256'].items():old.require(old.sha(path)==digest,'Head probe source/input changed: '+path)
    old.inherited_leases((4,));old.require(os.environ.get('CUDA_VISIBLE_DEVICES')==old.UUIDS[4],'Only physicalGPU4 may be visible')
    old.require(len(os.sched_getaffinity(0))==4,'Exactly four allocated CPU cores required')
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(4);torch.cuda.set_device(0);began=time.monotonic()
    custom=module(HERE/'e2b_fp32_head_autograd_v1.py','_frozen_FP32_head_VJP')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    record={'kind':'e2b_actual_native_head_numerical_v2','plan_sha256':old.sha(args.plan),'physical_gpu':4,'uuid':old.UUIDS[4],
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'GPU6_excluded':True,'source_sha256':plan['source_sha256'],
        'scope':'Head-only math accuracy on regenerated native actual BF16 states/head weights; native-vLLM hidden-state equality unmeasured; no actor, training/quality or changed density gate'}
    try:
        torch.manual_seed(7);tiny=torch.randn(2,16,device='cuda',dtype=torch.bfloat16,requires_grad=True)
        weight=torch.randn(16,32,device='cuda',dtype=torch.bfloat16)
        trial=custom.project(tiny,weight.t())
        tiny_grad=torch.autograd.grad(torch.log_softmax(torch.tanh(trial/30)*30,-1)[:,0].sum(),tiny)[0]
        old.require(trial.dtype==torch.float32 and tiny_grad.dtype==torch.bfloat16 and bool(torch.isfinite(tiny_grad).all()),'Unsupported/nonfinite FP32-output mm VJP')
        record['FP32_output_autograd_supported']=True
        record['custom_hidden_VJP']='incoming.float() @ weight.float(), cast result to BF16; frozen weight only'
        record['precision_controls']={'TF32':False,'FP16_reduced_precision_reduction':False,'BF16_reduced_precision_reduction':False}
    except Exception as exc:
        record.update(status='early_rejected_autograd',error=f'{type(exc).__name__}: {exc}',full_model_loaded=False,worker_seconds=time.monotonic()-began)
        old.write(args.output/'head-numerical.json',record);print(json.dumps({'status':record['status']}));return
    native=module(HERE/'e2b_grpo_native_v2.py','_head_native_factory')
    policy=native.make_policy(device='cuda:0');policy.eval()
    row=json.loads(Path(plan['native_continuation']).read_text())['rows'][0];ids=torch.tensor(row['input_ids'],device='cuda',dtype=torch.long)
    positions=torch.tensor(row['positions'],device='cuda',dtype=torch.long)
    with torch.no_grad():states=policy(ids.unsqueeze(0)).squeeze(0).index_select(0,positions-1).detach().contiguous()
    weights=policy.lm_head.weight.detach();cap=policy.config.final_logit_softcapping
    old.require(states.dtype==weights.dtype==torch.bfloat16 and states.shape[0]==32 and cap==30,'Actual represented head contract changed')
    record.update(hidden_shape=list(states.shape),weight_shape=list(weights.shape),hidden_sha256=tensor_sha(states),weight_sha256=tensor_sha(weights),
        regenerated_native_inputs=True,softcap=cap)
    del policy;torch.cuda.empty_cache();targets=ids.index_select(0,positions)
    upstream=torch.tensor(plan['incoming_selected_logprob_gradient'],device='cuda',dtype=torch.float64)
    old.require(upstream.tolist()==[-1/32]*32,'Preselected identical nonzero incoming gradient changed')
    weight64=weights.double();state64=states.double().requires_grad_(True)
    logits64=state64@weight64.t();soft64=torch.tanh(logits64/cap)*cap
    logps64=torch.log_softmax(soft64,-1).gather(1,targets[:,None]).squeeze(1)
    grad64=torch.autograd.grad(logps64,state64,grad_outputs=upstream)[0]
    reference=logps64.detach();grad_reference=grad64.detach()
    proof={'represented_hidden':states.cpu(),'selected_token_ids':targets.cpu(),'incoming_logprob_gradient':upstream.cpu(),
        'reference_FP64_selected_logprobs':reference.cpu(),'reference_FP64_hidden_VJP':grad_reference.cpu()}
    outlier=31;competitors=soft64[outlier].topk(3).indices.tolist();checks=[]
    for token in sorted(set(competitors+[targets[outlier].item()])):
        terms=(states[outlier].double()*weight64[token]).cpu().tolist();cpu=math.fsum(terms);gpu=logits64[outlier,token].item()
        checks.append({'row':outlier,'vocab_token_id':token,'GPU_FP64_dot':gpu,'CPU_fsum_dot':cpu,'abs_error':abs(cpu-gpu),
            'passed':abs(cpu-gpu)<=1e-10*max(1,abs(cpu))})
    record['CPU_fsum_dot_checks']=checks
    del logits64,soft64,logps64,state64,weight64,grad64;torch.cuda.empty_cache()
    variants={}
    for name,fp32,sliced in [('native_BF16_M32',False,False),('native_BF16_M1',False,True),('candidate_FP32_M32',True,False),('candidate_FP32_M1',True,True)]:
        old.require(time.monotonic()-began<80,'Head probe inner80s budget exceeded')
        current=states.detach().clone().requires_grad_(True)
        def project(x):return custom.project(x,weights) if fp32 else torch.nn.functional.linear(x,weights)
        logits=torch.cat([project(x.unsqueeze(0)) for x in current],dim=0) if sliced else project(current)
        soft=torch.tanh(logits/cap)*cap
        logps=torch.log_softmax(soft.float(),-1).gather(1,targets[:,None]).squeeze(1)
        grad=torch.autograd.grad(logps,current,grad_outputs=upstream.float())[0]
        if name=='native_BF16_M32':
            original=torch.tensor(row['actor_generated_vs_native']['native_teacher_forced_logprobs'],device='cuda',dtype=torch.float32)
            record['original_native_selected_scores_reproduced']=torch.equal(logps,original)
            record['original_native_score_max_abs_difference']=(logps-original).abs().max().item()
        variants[name]={'output_dtype':str(logits.dtype),'forward':metric(logps,reference),'hidden_VJP':metric(grad,grad_reference,gradient=True),
            'selected_logprobs':logps.tolist(),'outlier_selected_logprob':logps[outlier].item()}
        proof[name+'_selected_logprobs']=logps.detach().cpu();proof[name+'_hidden_VJP']=grad.detach().cpu()
        del current,logits,soft,logps,grad;torch.cuda.empty_cache()
    torch.cuda.synchronize();record['variants']=variants
    record['status']='component_accuracy_supported' if record['original_native_selected_scores_reproduced'] and all(c['passed'] for c in checks) and all(variants[n]['forward']['passed'] and variants[n]['hidden_VJP']['passed'] for n in ('candidate_FP32_M32','candidate_FP32_M1')) else 'component_accuracy_held'
    save_file(proof,str(args.output/'head-proof.safetensors'));record.update(proof_sha256=old.sha(args.output/'head-proof.safetensors'),
        worker_seconds=time.monotonic()-began,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    old.require(record['peak_reserved_bytes']<=20*2**30,'Head probe allocator exceeded20GiB')
    old.write(args.output/'head-numerical.json',record);print(json.dumps({'status':record['status'],'output':str(args.output/'head-numerical.json')}))


if __name__=='__main__':main()
