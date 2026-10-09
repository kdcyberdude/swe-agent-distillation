"""Held retained-head chunk screen; original selected objective and admission reused."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import sys
import time
from types import FunctionType

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='grpo31-TRAIN-tiled-FP32-head-resume-20261008'
PREPARATION=HERE/(PREFIX+'-preparation-v1.json')
ACTUAL_PLAN=HERE/(PREFIX+'-admitted-plan-v1.json')
ORIGINAL=HERE/'grpo31-TRAIN-local-head-boundary-resume-20261008-worker-v2.py'
ORIGINAL_SHA='4eebbf772480a8e1f7942baf8f9a1a0a92d67730cc3dc32a6b7a41f0cf009ee9'


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def original():
    if sha(ORIGINAL)!=ORIGINAL_SHA:raise ValueError('Frozen original operand/admission source changed')
    spec=importlib.util.spec_from_file_location('_grpo31_tiled_head_original',ORIGINAL)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def admission(path,output):
    old=original()
    namespace=dict(old.admission.__globals__,PREPARATION=PREPARATION,ACTUAL_PLAN=ACTUAL_PLAN)
    function=FunctionType(old.admission.__code__,namespace,old.admission.__name__,
        old.admission.__defaults__,old.admission.__closure__)
    function.__kwdefaults__=old.admission.__kwdefaults__
    spec,lease=function(path,output)
    old.require(spec['batch_sizes']==[2,128] and spec['vocabulary_tile']==2048
       and spec['prescribed_variants']==['whole_FP32_control','tiled_FP32_candidate'],
       'Exact retained chunk geometry and precision routes required')
    return old,spec,lease


def run(path,output):
    began=time.monotonic();old,spec,lease=admission(path,output)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Tiled head GPU120s')))
    signal.alarm(120);output.mkdir(parents=True,exist_ok=False)
    import torch
    from safetensors.torch import load_file,save_file
    sys.path.insert(0,str(ROOT/'benchmarks'))
    from resum_training import selected_logprobs
    from grpo31_TRAIN_tiled_FP32_head_operation_resume_20261008 import make_head
    old.require(selected_logprobs.__module__=='resum_training' and torch.cuda.device_count()==1,
        'Original selected objective and one leased device required')
    uuid=str(torch.cuda.get_device_properties(0).uuid)
    if not uuid.startswith('GPU-'):uuid='GPU-'+uuid
    old.require(uuid==spec['gpu_uuid'],'Exact physical GPU1 required')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.set_float32_matmul_precision('highest')
    old.inventory(spec['source_sha256'])
    rows=old.operands(spec);identity=rows[0]['effective_head']
    weight=torch.from_file(identity['path'],shared=False,size=262144*5376,
        dtype=torch.bfloat16).reshape(262144,5376).to('cuda')
    resident=(weight.untyped_storage().data_ptr(),weight._version)
    represented=[load_file(row['tensor']['path'],device='cuda')['hidden_BF16'] for row in rows]
    reports=[]
    for count in spec['batch_sizes']:
        assignments=[rows[index%2]['action_index'] for index in range(count)]
        hidden=torch.cat([represented[index%2] for index in range(count)],dim=0)
        ids=torch.tensor([0]+[rows[index%2]['selected_token_id'] for index in range(count)],dtype=torch.long,device='cuda')
        positions=torch.arange(1,count+1,dtype=torch.long,device='cuda')
        for variant in spec['prescribed_variants']:
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            baseline=torch.cuda.memory_allocated();setup=time.monotonic()
            fp32_weight=weight.float() if variant=='whole_FP32_control' else None
            torch.cuda.synchronize();setup_seconds=time.monotonic()-setup
            h=hidden.detach().clone().requires_grad_(True);calls=[];trace=[];first_pre=[]
            if variant=='whole_FP32_control':
                def actual_head(states):
                    with torch.autocast(device_type=states.device.type,enabled=False):
                        return torch.nn.functional.linear(states.float(),fp32_weight)
            else:actual_head=make_head(torch,weight,spec['vocabulary_tile'],trace.append)
            def head(states):
                value=actual_head(states);calls.append(states.shape[0])
                if not first_pre:first_pre.append(value[:2].detach().clone())
                return value
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            operation_began=time.monotonic();start.record()
            score=selected_logprobs(h,head,ids,positions,chunk_size=128,softcap=30.)
            gradient,=torch.autograd.grad(score,h,torch.ones_like(score))
            end.record();torch.cuda.synchronize()
            elapsed=time.monotonic()-operation_began
            old.require(len(calls)==2 and calls==[count,count]
                and score.dtype==torch.float32 and gradient.dtype==torch.bfloat16
                and all(bool(torch.isfinite(value).all()) for value in (score,gradient,first_pre[0])),
                'Original checkpoint recompute and finite FP32/BF16 boundaries required')
            if variant=='tiled_FP32_candidate':
                old.require([entry['phase'] for entry in trace]==['forward','forward','backward']
                    and all(entry['saved_weight_storage']==resident[0] for entry in trace)
                    and all(entry.get('saved_FP32_weight_tiles',0)==0 for entry in trace)
                    and trace[-1]['accumulation_dtype']==trace[-1]['returned_gradient_dtype']=='torch.float32',
                    'Actual tiled BF16 alias and complete FP32 VJP accumulation required')
            peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
            target=output/('batch-%03d-%s.safetensors'%(count,variant))
            payload={'hidden_BF16':h.detach().cpu(),'selected_logprob_FP32':score.detach().cpu(),
                'gH_BF16':gradient.detach().cpu(),'first_two_pre_logits_FP32':first_pre[0].cpu()}
            save_file(payload,str(target))
            reports.append(dict(batch_size=count,variant=variant,action_row_assignment=assignments,
                payload=dict(path=str(target),sha256=sha(target)),original_head_calls=len(calls),
                GPU_baseline_allocated_bytes=baseline,GPU_peak_allocated_bytes=peak,
                GPU_peak_reserved_bytes=reserved,precision_setup_seconds=setup_seconds,
                operation_wall_seconds=elapsed,operation_CUDA_milliseconds=start.elapsed_time(end),
                repeated_retained_rows=count!=2,trace=trace))
            del head,actual_head,fp32_weight,h,score,gradient,payload,first_pre,trace,calls,start,end
        del hidden,ids,positions
    old.require(resident==(weight.untyped_storage().data_ptr(),weight._version),'Original BF16 resident alias changed')
    report=dict(schema='grpo31_tiled_FP32_head_actual_chunk_screen_v1',status='ACTUAL_TILED_FP32_HEAD_CHUNKS_CAPTURED',
        queue_lease=lease,actual_native_capture=spec['actual_capture'],actual_reference_vectors=spec['actual_reference_vectors'],
        batches=reports,original_selected_logprobs_source_unchanged=True,original_chunk_size=128,
        incoming_selected_logprob_gradient=1.0,vocabulary_tile=2048,
        persistent_BF16_head_bytes=2818572288,persistent_FP32_candidate_head_bytes=0,
        maximum_transient_FP32_candidate_weight_tile_bytes=44040192,
        constant_head_original_BF16_storage_preserved=True,FP32_head_TF32_allowed=False,
        BF16_reduced_precision_reduction_allowed=False,torch_version=torch.__version__,
        local_import_inventory=old.inventory(spec['source_sha256']),wall_seconds=time.monotonic()-began,
        LLM_engine_loads=0,HTTP_requests=0,new_rollouts=0,optimizer_steps=0,
        full_policy_native_derivative_qualified=False,real32768_backward_fit_qualified=False,
        quality_qualified=False,automatic_qualification=False)
    with (output/'result.json').open('x') as stream:json.dump(report,stream,sort_keys=True,allow_nan=False);stream.write('\n')
    signal.alarm(0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('DEFAULT_OFF');return
    if args.plan is None or args.output is None:raise ValueError('Exact admitted plan/output required')
    run(args.plan,args.output.resolve())


if __name__=='__main__':main()
