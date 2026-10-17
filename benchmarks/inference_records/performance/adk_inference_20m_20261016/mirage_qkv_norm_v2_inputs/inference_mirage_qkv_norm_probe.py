"""Compare Mirage QKV RMSNorm with inlined, compiled native IR arithmetic."""
import argparse
import json
import os
from pathlib import Path
import statistics
import uuid

from inference_mirage_probe import run_container


_ACTIVE=None


def child(spec,output):
    import torch
    from vllm.config import CompilationConfig,VllmConfig,set_current_vllm_config
    from vllm.config.kernel import KernelConfig,IrOpPriorityConfig
    from vllm import ir
    from inference_mirage_qkv_norm import QKVNorm
    from inference_mirage_probe import tensor,timings
    from mirage_projection import errors
    global _ACTIVE
    @torch.library.custom_op('mirage_norm_probe::qkv',mutates_args=('last',),device_types='cuda')
    def candidate(x:torch.Tensor,qw:torch.Tensor,kw:torch.Tensor,ones:torch.Tensor,last:torch.Tensor,
                  qheads:int,kvheads:int,eps:float)->torch.Tensor:
        return _ACTIVE(x,qw,kw,ones,last,qheads,kvheads,eps)
    @candidate.register_fake
    def fake(x,qw,kw,ones,last,qheads,kvheads,eps):return torch.empty_like(x)
    cfg=json.loads(Path('/model/config.json').read_text());cfg=cfg.get('text_config',cfg);rows=[]
    config=VllmConfig(compilation_config=CompilationConfig(mode=3,custom_ops=['none']),
        kernel_config=KernelConfig(ir_op_priority=IrOpPriorityConfig(rms_norm=['native'])))
    # This is the exact function VllmIRLoweringPass inserts for provider=native.
    # Plain torch.compile of RMSNorm.forward_native leaves the IR op opaque.
    native_impl=ir.ops.rms_norm.impls['native'].func_impl_fn
    options=dict(enable_auto_functionalized_v2=False,combo_kernels=True,benchmark_combo_kernel=True)
    for device,arch in ((0,120),(2,89)):
        torch.cuda.set_device(device);prop=torch.cuda.get_device_properties(device)
        if prop.major*10+prop.minor!=arch or str(prop.uuid).removeprefix('GPU-')!=spec['gpu_uuids'][device].removeprefix('GPU-'):
            raise ValueError('Pinned GPU/architecture mismatch')
        _ACTIVE=QKVNorm('/bundle',json.loads(Path('/bundle/completion.json').read_text()))
        for layer_type,d,kvheads in [('sliding_attention',256,8),('full_attention',512,2)]:
            layer=cfg['layer_types'].index(layer_type);prefix=f'model.language_model.layers.{layer}.self_attn.'
            qw=tensor(Path('/model'),prefix+'q_norm.weight').to(device);kw=tensor(Path('/model'),prefix+'k_norm.weight').to(device)
            qheads=16;eps=cfg['rms_norm_eps'];ones=torch.ones(d,dtype=torch.bfloat16,device=device);last=torch.empty(3,d,dtype=torch.bfloat16,device=device)
            with set_current_vllm_config(config):
                def native(x,q_weight,k_weight):
                    q,k,v=x.split([qheads*d,kvheads*d,kvheads*d],dim=-1)
                    return (native_impl(q.unflatten(-1,(qheads,d)),q_weight,eps,None).flatten(-2),
                            native_impl(k.unflatten(-1,(kvheads,d)),k_weight,eps,None).flatten(-2),
                            native_impl(v.unflatten(-1,(kvheads,d)),None,eps,None).flatten(-2))
                def backend(graph,inputs):
                    if any('vllm_ir' in str(node.target) for node in graph.graph.nodes):
                        raise ValueError('The native control must inline IR arithmetic')
                    (output/f'native_sm{arch}_d{d}_FX.txt').write_text(graph.code)
                    return torch._inductor.compile(graph,inputs,options=options)
                compiled=torch.compile(native,backend=backend,fullgraph=True,dynamic=False)
                for seed in (42,43):
                    torch.manual_seed(seed);x=torch.randn(1,(qheads+2*kvheads)*d,dtype=torch.bfloat16,device=device)
                    control=compiled(x,qw,kw);run=lambda:candidate(x,qw,kw,ones,last,qheads,kvheads,eps)
                    value=run();torch.cuda.synchronize();reference=[]
                    for part,weight in zip(x.split([qheads*d,kvheads*d,kvheads*d],dim=-1),(qw,kw,None)):
                        heads=part.view(-1,d).double();normalized=heads*torch.rsqrt(heads.square().mean(-1,keepdim=True)+eps)
                        reference.append((normalized.to(torch.bfloat16).double()*weight.double()).flatten() if weight is not None else normalized.flatten())
                    refs=torch.cat(reference)[None,:];native_value=torch.cat(control,dim=-1)
                    row=dict(device=device,arch=arch,head_dim=d,qheads=qheads,kvheads=kvheads,seed=seed,
                        native_error=errors(native_value,refs),candidate_error=errors(value,refs),
                        native_BF16_mismatches=int((native_value!=value).sum()))
                    stream=torch.cuda.Stream(device=device);stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):fresh=candidate(-x,qw,kw,ones,last,qheads,kvheads,eps)
                    stream.synchronize();row['fresh_stream_error']=errors(fresh,-refs)
                    static=x.clone();graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=torch.cuda.Stream(device=device)):
                        replayed=candidate(static,qw,kw,ones,last,qheads,kvheads,eps)
                    before=_ACTIVE.hits(device);static.copy_(-x);graph.replay();torch.cuda.synchronize()
                    row['replay_hits']=_ACTIVE.hits(device)-before;row['graph_replay_error']=errors(replayed,-refs)
                    head=x.view(-1,d);expected_snapshot=-head[torch.tensor([0,qheads,qheads+kvheads],device=device)]
                    row['snapshot_exact']=bool(torch.equal(last,expected_snapshot))
                    row['passed']=row['replay_hits']==1 and row['snapshot_exact'] and all(row[k]['relative_l2']<=.01 and row[k]['max_error_over_reference_rms']<=.1
                        for k in ('native_error','candidate_error','fresh_stream_error','graph_replay_error'))
                    if row['passed']:
                        row['native_cold_before_us']=timings(lambda:compiled(x,qw,kw),True)
                        row['mirage_cold_us']=timings(run,True);row['native_cold_after_us']=timings(lambda:compiled(x,qw,kw),True)
                        row['native_hot_us']=timings(lambda:compiled(x,qw,kw),False);row['mirage_hot_us']=timings(run,False)
                        row['cold_speedup']=min(statistics.median(row['native_cold_before_us']),statistics.median(row['native_cold_after_us']))/statistics.median(row['mirage_cold_us'])
                    else:row['cold_speedup']=0.
                    rows.append(row);(output/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
                    torch.save(dict(x=x.cpu(),qw=qw.cpu(),kw=kw.cpu(),native=native_value.cpu(),mirage=value.cpu(),reference=refs.cpu(),fresh=fresh.cpu(),replay=replayed.cpu()),
                        output/f'sm{arch}_d{d}_seed{seed}.pt')
                    print(json.dumps({k:row[k] for k in ('arch','head_dim','seed','passed','native_BF16_mismatches','cold_speedup')}),flush=True)
    (output/'completion.json').write_text(json.dumps(dict(completed=True,promoted=False,rows=rows,
        native_IR_inlined=True,inductor_options=options,minimum_cold_speedup=1.1,
        scope='Exact native IR implementation function inlined as VllmIRLoweringPass does, then compiled with original combo-kernel settings and inference mode. FX rejects opaque IR nodes. Norm-only chain allows more fusion than production RoPE-interleaved ordering: conservative leaf baseline. No attention/RoPE change. Pinned Mirage arithmetic/actual head weights, F64, fresh stream, graph counts/snapshots; no whole-model speed or functional-quality qualification.'),indent=2)+'\n')


def parent(args,spec):
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=spec['gpu_uuids']:raise ValueError('Reserveall0–5/exclude6')
    from inference_mirage_probe import sha
    if sha(Path(spec['bundle'])/'completion.json')!=spec['bundle_completion_sha256']:raise ValueError('CPU bundle changed')
    for name,digest in spec['frozen_sha256'].items():
        if sha(Path(spec['frozen'])/name)!=digest:raise ValueError('Frozen source changed')
    args.output.mkdir(parents=True,exist_ok=False);name='adk-qkv-norm-'+uuid.uuid4().hex[:12]
    command=['docker','run','--rm','--name',name,'--gpus','"device=0,1,2,3,4,5"','--cpus','16','--memory','64g',
        '--shm-size','4g','-e','CUDA_VISIBLE_DEVICES='+','.join(spec['gpu_uuids']),'-e','OMP_NUM_THREADS=1',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','TORCHINDUCTOR_COMPILE_THREADS=1','-e','TORCHINDUCTOR_CACHE_DIR=/out/cache']
    for source,target,ro in [(spec['frozen'],'/probe',True),(spec['bundle'],'/bundle',True),(spec['model'],'/model',True),
            (str(args.spec.resolve()),'/spec.json',True),(str(args.output.resolve()),'/out',False)]:
        command+=['--mount',f'type=bind,source={source},target={target}'+(',readonly' if ro else '')]
    command+=['--entrypoint','/usr/bin/timeout',spec['image_id'],'--signal=TERM','--kill-after=10s','340s','/usr/bin/python3',
        '/probe/inference_mirage_qkv_norm_probe.py','--child','--spec','/spec.json','--output','/out']
    (args.output/'launch.json').write_text(json.dumps(dict(command=command,spec=spec),indent=2)+'\n');run_container(command,name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--child',action='store_true')
    args=parser.parse_args();spec=json.loads(args.spec.read_text())
    if args.child:
        import torch
        with torch.inference_mode():child(spec,args.output)
    else:parent(args,spec)
