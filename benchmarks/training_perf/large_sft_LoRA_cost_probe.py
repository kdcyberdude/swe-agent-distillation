"""Isolated eager rank32 LoRA geometry cost, without frozen projection work.

Extract the actual factory forward. Substitute a preallocated BF16 base output
and seeded nonzero parameters/inputs. Time genuine-forward plus replay/backward
on each GPU type. This is a conditional cost estimate, not in-model attribution,
training, an optimized implementation, a speedup or an MFU measurement.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import statistics
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
FACTORY=ROOT/'benchmarks/resum_training.py'
CASES=(('local_q',8192),('local_v',4096),('global_q',16384))


def forward_source():
    tree=ast.parse(FACTORY.read_text())
    factories=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='make_policy']
    assert len(factories)==1
    classes=[n for n in factories[0].body if isinstance(n,ast.ClassDef) and n.name=='LoRALinear']
    assert len(classes)==1
    methods=[n for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name=='forward']
    assert len(methods)==1
    node=methods[0];node.returns=None
    for arg in node.args.args:arg.annotation=None
    return ast.unparse(node)+'\n'


def validate(plan):
    assert plan['physical_gpus']==[3,0] and len(plan['GPU_UUIDs'])==6
    assert plan['cases']==[list(row) for row in CASES]
    assert plan['tokens']==1024 and plan['hidden']==5376 and plan['rank']==32 and plan['alpha']==64
    assert plan['worker_seconds']==120 and plan['host_GiB']==8 and plan['GPU_GiB']==4 and plan['updates']==0
    assert plan['samples']==5 and plan['calls_per_sample']==8
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate(json.loads(args.plan.read_text()))
    for path,digest in plan['source_sha256'].items():
        with Path(path).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,path
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    import torch
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    scope={};exec(compile(forward_source(),str(FACTORY)+':extracted_LoRA_forward','exec'),scope)
    forward=scope['forward']
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s LoRA geometry cost')));signal.alarm(120)
    args.output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    report=dict(complete=False,passed=False,cases=[],source_sha256=plan['source_sha256'],
        actual_factory_forward_source=forward_source(),actual_SFT_FLOPs_credited=0,MFU_qualified=False,
        optimized_candidate=False,training_quality_qualified=False,scope=__doc__)
    def publish():
        report['seconds']=time.monotonic()-began
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        for card in plan['physical_gpus']:
            torch.cuda.set_device(card);props=torch.cuda.get_device_properties(card)
            assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][card].lower().removeprefix('gpu-')
            torch.cuda.set_per_process_memory_fraction(4*2**30/props.total_memory,card)
            torch.cuda.reset_peak_memory_stats(card)
            for name,width in CASES:
                torch.manual_seed(731+width)
                x=torch.randn(1,1024,5376,device=card,dtype=torch.bfloat16).requires_grad_()
                base=torch.randn(1,1024,width,device=card,dtype=torch.bfloat16)
                incoming=torch.randn_like(base)
                a=torch.nn.Linear(5376,32,bias=False,device=card,dtype=torch.float32)
                b=torch.nn.Linear(32,width,bias=False,device=card,dtype=torch.float32)
                projection=SimpleNamespace(lora_A=a,lora_B=b,scaling=2.,base_layer=lambda _:base)
                def operation():
                    with torch.no_grad():genuine=forward(projection,x)
                    replay=forward(projection,x)
                    gradients=torch.autograd.grad(replay,(x,a.weight,b.weight),incoming)
                    return genuine,gradients
                for _ in range(3):outputs=operation()
                assert all(bool(torch.isfinite(t).all()) for t in (outputs[0],*outputs[1]))
                del outputs
                samples=[];wall=[]
                for _ in range(5):
                    torch.cuda.synchronize(card);start=torch.cuda.Event(enable_timing=True);stop=torch.cuda.Event(enable_timing=True)
                    before=time.monotonic();start.record()
                    for _ in range(8):outputs=operation()
                    stop.record();stop.synchronize();wall.append((time.monotonic()-before)/8)
                    samples.append(start.elapsed_time(stop)/8000);del outputs
                report['cases'].append(dict(physical_gpu=card,name=name,tokens=1024,input_width=5376,output_width=width,
                    rank=32,parameter_dtype='float32',input_and_output_dtype='bfloat16',
                    genuine_forward_plus_replay_and_backward_seconds=samples,median_seconds=statistics.median(samples),
                    wall_seconds_per_call=wall,all_sampled_outputs_and_three_gradients_finite=True))
                publish();del operation,projection,a,b,x,base,incoming
                torch.cuda.synchronize(card);torch.cuda.empty_cache()
            assert torch.cuda.max_memory_reserved(card)<=4*2**30
            report.setdefault('peak_Torch_reserved_bytes',{})[str(card)]=torch.cuda.max_memory_reserved(card)
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=8*2**30
        assert not flags.allow_tf32 and not flags.allow_bf16_reduced_precision_reduction and not flags.allow_fp16_reduced_precision_reduction
        report.update(complete=True,passed=True,strict_matmul_flags_preserved=True,
            limitation='Seeded isolated geometry, same eager factory forward and ordinary autograd. Frozen base output is preallocated; its GEMM/input-gradient work omitted. No actual model-value distribution, runtime contention or full-loop saving measured. Multiplying by192packets/layer is only a full1024-packet conditional estimate; six real tails are shorter.')
    except BaseException as error:report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:signal.alarm(0);publish()


if __name__=='__main__':main()
