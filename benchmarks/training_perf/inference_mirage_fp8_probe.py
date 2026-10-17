"""Bounded actual-image GPU screen of Mirage-generated original FP8 products."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import uuid

from inference_mirage_probe import run_container


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def child(spec,output):
    import torch
    from safetensors import safe_open
    from inference_mirage_fp8_graph import load
    from inference_mirage_probe import timings
    from vllm.model_executor.layers.quantization.utils import fp8_utils as utils
    model=Path('/model');path=model/'layers-0.safetensors'
    if sha(path)!=spec['weight_file_sha256']:
        raise ValueError('Original FP8 layer bytes changed')
    with safe_open(path,framework='pt',device='cpu') as source:
        prefix='model.language_model.layers.0.mlp.'
        weights={name:source.get_tensor(prefix+name) for name in ('gate_proj.weight','up_proj.weight',
            'down_proj.weight','gate_proj.weight_scale_inv','up_proj.weight_scale_inv','down_proj.weight_scale_inv')}
    pairs=[(torch.cat([weights['gate_proj.weight'],weights['up_proj.weight']]),
            torch.cat([weights['gate_proj.weight_scale_inv'],weights['up_proj.weight_scale_inv']])),
           (weights['down_proj.weight'],weights['down_proj.weight_scale_inv'])]
    records=json.loads(Path('/kernels/manifest.json').read_text())['records'];rows=[]
    def compare(value,expected):
        d=value.double()-expected
        return dict(relative_l2=(d.norm()/expected.norm().clamp_min(1e-30)).item(),
                    max_error_over_reference_rms=(d.abs().max()/expected.square().mean().sqrt().clamp_min(1e-30)).item())
    for device,arch in spec.get('devices',((0,120),(2,89))):
        torch.cuda.set_device(device);prop=torch.cuda.get_device_properties(device)
        if prop.major*10+prop.minor!=arch or str(prop.uuid).removeprefix('GPU-')!=spec['gpu_uuids'][device].removeprefix('GPU-'):
            raise ValueError('Pinned physical GPU/architecture mismatch')
        for cpu_weight,cpu_scale in pairs:
            if cpu_weight.dtype!=torch.float8_e4m3fn or cpu_scale.dtype!=torch.bfloat16:
                raise ValueError('Preserve original FP8 values and checkpoint scales')
            weight,scale=cpu_weight.to(device),cpu_scale.float().to(device);n,k=weight.shape
            for m in (1,5,6):
                torch.manual_seed(42);x=torch.randn(m,k,dtype=torch.bfloat16,device=device)
                a,sa=utils.per_token_group_quant_fp8(x,128,use_ue8m0=False)
                columns=torch.tensor([0,31,63,127,128,255,n-1],device=device)
                represented=a.float().double()*sa.double().repeat_interleave(128,dim=1)
                w=weight.float()[columns].double()*scale[columns//128].double().repeat_interleave(128,dim=1)
                expected=represented@w.t()
                native=lambda:utils.w8a8_triton_block_scaled_mm(a,weight,sa,scale,[128,128],torch.bfloat16)
                control=native();before=timings(native,True);hot=timings(native,False)
                stem=f'sm{arch}_m{m}_k{k}_n{n}'
                torch.save(dict(x=x.cpu(),a=a.cpu(),a_scale=sa.cpu(),native=control.cpu(),
                                reference=expected.cpu(),columns=columns.cpu()),output/(stem+'_inputs.pt'))
                for record in [r for r in records if (r['m'],r['k'],r['n'])==(m,k,n)]:
                    kernel=load('/kernels',record);expanded=scale.repeat_interleave(record['scale_repeats'],dim=0)
                    def candidate(aa=a,ss=sa):
                        value=torch.empty((m,n),device=device,dtype=torch.bfloat16)
                        kernel[(n//record['tile_n'],1,1)](value,aa,weight,ss,expanded,
                            num_warps=record['num_warps'],num_stages=record['num_stages'])
                        return value
                    value=candidate();torch.cuda.synchronize()
                    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        fresh_a=(-a.float()).to(torch.float8_e4m3fn)
                        fresh=candidate(fresh_a,sa)
                    stream.synchronize()
                    static=a.clone();graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=torch.cuda.Stream(device=device)):
                        replayed=candidate(static,sa)
                    static.copy_(fresh_a);graph.replay();torch.cuda.synchronize()
                    row=dict(record,arch=arch,device=device,native_cold_before_us=before,native_hot_us=hot,
                        native_BF16_identical=bool(torch.equal(value,control)),finite=bool(torch.isfinite(value).all()),
                        native_error=compare(control[:,columns],expected),candidate_error=compare(value[:,columns],expected),
                        fresh_stream_error=compare(fresh[:,columns],-expected),graph_replay_error=compare(replayed[:,columns],-expected))
                    row['passed']=row['finite'] and row['native_BF16_identical'] and all(row[key]['relative_l2']<=.01 and
                        row[key]['max_error_over_reference_rms']<=.1 for key in ('native_error','candidate_error','fresh_stream_error','graph_replay_error'))
                    if row['passed']:
                        row['mirage_cold_us']=timings(candidate,True);row['mirage_hot_us']=timings(candidate,False)
                    rows.append(row)
                    torch.save(dict(candidate=value.cpu(),fresh=fresh.cpu(),replayed=replayed.cpu()),
                               output/(stem+f'_tn{record["tile_n"]}_outputs.pt'))
                after=timings(native,True)
                for row in rows[-3:]:
                    row['native_cold_after_us']=after
                    row['cold_speedup']=min(statistics.median(before),statistics.median(after))/statistics.median(row['mirage_cold_us']) if row['passed'] else 0.
                (output/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
                print(json.dumps(dict(arch=arch,m=m,k=k,n=n,passed=sum(r['passed'] for r in rows[-3:]),best_cold_speedup=max(r['cold_speedup'] for r in rows[-3:]))),flush=True)
    selected=[]
    for row in rows:
        if not row['passed'] or row['cold_speedup']<1.1:continue
        key=(row['arch'],row['m'],row['k'],row['n']);prior=next((r for r in selected if (r['arch'],r['m'],r['k'],r['n'])==key),None)
        if prior is None:selected.append(row)
        elif row['cold_speedup']>prior['cold_speedup']:selected[selected.index(prior)]=row
    (output/'completion.json').write_text(json.dumps(dict(completed=True,promoted=False,minimum_cold_speedup=1.1,
        selected=selected,rows=rows,scope='Actual Mirage-generated FP8 graph, original weight/scales and native input quantizer. Full native BF16 equality, sampled same-input FP64, fresh stream, graph replay, hot/cold operation checks. No model quality, sustained speed or instrumented model-admission qualification.'),indent=2)+'\n')


def parent(args,spec):
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=spec['gpu_uuids']:
        raise ValueError('Reserve all physical GPUs0–5 and exclude6')
    for key in ('kernel_manifest','cpu_semantics','offline_completion'):
        if sha(Path(spec[key]))!=spec[key+'_sha256'] or not json.loads(Path(spec[key]).read_text())['completed']:
            raise ValueError('Require the hashed completed CPU prerequisite: '+key)
    for name,digest in spec['frozen_sha256'].items():
        if sha(Path(spec['frozen'])/name)!=digest:raise ValueError('Frozen source changed')
    args.output.mkdir(parents=True,exist_ok=False);name='adk-mirage-fp8-'+uuid.uuid4().hex[:12]
    command=['docker','run','--rm','--name',name,'--gpus','"device=0,1,2,3,4,5"','--cpus','16','--memory','64g',
        '--shm-size','4g','-e','CUDA_VISIBLE_DEVICES='+','.join(spec['gpu_uuids']),'-e','OMP_NUM_THREADS=1',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','TRITON_CACHE_DIR=/out/cache',
        '--mount',f'type=bind,source={spec["frozen"]},target=/probe,readonly',
        '--mount',f'type=bind,source={spec["kernel_directory"]},target=/kernels,readonly',
        '--mount',f'type=bind,source={spec["model"]},target=/model,readonly',
        '--mount',f'type=bind,source={args.spec.resolve()},target=/spec.json,readonly',
        '--mount',f'type=bind,source={args.output.resolve()},target=/out',
        '--entrypoint','/usr/bin/timeout',spec['image_id'],'--signal=TERM','--kill-after=10s','340s',
        '/usr/bin/python3','/probe/inference_mirage_fp8_probe.py','--child','--spec','/spec.json','--output','/out']
    (args.output/'launch.json').write_text(json.dumps(dict(command=command,spec=spec),indent=2)+'\n');run_container(command,name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--child',action='store_true')
    args=parser.parse_args();spec=json.loads(args.spec.read_text())
    child(spec,args.output) if args.child else parent(args,spec)
