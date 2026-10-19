"""Numerical screen of native compiled RMSNorm under default/stable policies."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

WIDTHS=(256,512,5376)
BATCHES=(1,512,2048)
WEIGHTS={256:'model.language_model.layers.15.self_attn.q_norm.weight',512:'model.language_model.layers.35.self_attn.q_norm.weight',5376:'model.language_model.layers.15.input_layernorm.weight'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reduction_relative_bound(width):
    # BF16 squares are exact FP32 products for the declared finite input range.
    # gamma covers positive summation, mean, represented eps and its addition;
    # eight FP32 units conservatively cover rsqrt, with one further multiply.
    u=2**-24;gamma=(width+3)*u/(1-(width+3)*u)
    return (1+8*u)*(1+u)/math.sqrt(1-gamma)-1


def native_function(source):
    tree=ast.parse(source);nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='rms_norm']
    if len(nodes)!=1:raise ValueError('Require the frozen native RMSNorm definition')
    node=nodes[0];node.decorator_list=[]
    import torch
    namespace=dict(torch=torch,Tensor=torch.Tensor)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<frozen_native_vllm_rms_norm>','exec'),namespace)
    return namespace['rms_norm']


def reference_and_interval(x,weight,epsilon):
    import torch
    exact=x.double();z=exact*torch.rsqrt(exact.square().mean(-1,keepdim=True)+epsilon)
    error=z.abs()*reduction_relative_bound(x.shape[-1]);low,high=z-error,z+error
    if weight is not None:
        # Cover both the native explicit BF16 intermediate and a compiler-fused
        # path that retains FP32 until the final store. Report ideal FP64 error
        # separately; this interval does not require matching native rounding.
        low=torch.minimum(low,low.to(torch.bfloat16).double());high=torch.maximum(high,high.to(torch.bfloat16).double())
        a,b=low*weight.double(),high*weight.double();low,high=torch.minimum(a,b),torch.maximum(a,b)
        rounding=torch.maximum(low.abs(),high.abs())*2**-24;low,high=low-rounding,high+rounding
        ideal=z*weight.double()
    else:ideal=z
    return ideal,low.to(torch.bfloat16).double(),high.to(torch.bfloat16).double()


def numerical_report(actual,ideal,low,high):
    import torch
    if actual.dtype!=torch.bfloat16 or actual.shape!=ideal.shape:raise ValueError('Preserve native BF16 output shape')
    value=actual.double();error=(value-ideal).abs();finite=bool(torch.isfinite(value).all())
    violations=int(((value<low)|(value>high)|~torch.isfinite(value)).sum())
    flat=error.flatten();largest=torch.topk(flat,min(8,flat.numel()))
    return dict(finite=finite,interval_violations=violations,max_absolute_FP64_error=float(flat.max()),RMS_FP64_error=float(error.square().mean().sqrt()),
        unambiguous_interval_elements=int((low==high).sum()),elements=actual.numel(),
        largest_errors=[dict(flat_index=int(i),absolute_error=float(v)) for v,i in zip(largest.values,largest.indices)],
        passed=finite and violations==0)


def worker(spec,output,mode):
    import importlib.util
    import torch
    from safetensors import safe_open
    from torch._inductor import config,metrics
    from inference_adk_qat_attention_probe import validate_device_identity
    stable=mode.startswith('stable');visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible!=spec['gpu_uuid'] or (config.deterministic,config.batch_invariant)!=(stable,stable):raise ValueError('Wrong leased device or compiler policy')
    prop=torch.cuda.get_device_properties(0);validate_device_identity(prop,visible);torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(6*2**30/prop.total_memory,0)
    source=Path(importlib.util.find_spec('vllm').origin).parent/'ir/ops/layernorm.py'
    if sha(source)!=spec['native_IR_sha256']:raise ValueError('Installed native normalization source changed')
    for name,digest in spec['input_sha256'].items():
        if sha(Path('/inputs')/name)!=digest:raise ValueError('Retained BF16 fixture changed')
    model=Path('/model')
    if sha(model/'config.json')!=spec['model_config_sha256'] or [dict(name=p.name,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in sorted(model.glob('*.safetensors'))]!=spec['weights']:raise ValueError('Original model changed')
    output.mkdir(exist_ok=False);torch._dynamo.config.recompile_limit=64
    operation=torch.compile(native_function(source.read_text()),fullgraph=True,dynamic=True);reports=[];first_rows={};metrics.reset()
    capture=torch.load('/inputs/layer15.pt',map_location='cpu',weights_only=True)['native']
    if capture.shape!=(1,5376) or capture.dtype!=torch.bfloat16:raise ValueError('Wrong retained down-projection fixture')
    epsilon=spec['epsilon'];started=time.monotonic()
    with torch.inference_mode(),safe_open(model/'model.safetensors',framework='pt',device='cpu') as file:
        for width in WIDTHS:
            learned=file.get_tensor(WEIGHTS[width])
            if learned.shape!=(width,) or learned.dtype!=torch.bfloat16:raise ValueError('Preserve represented native BF16 norm weights')
            generator=torch.Generator().manual_seed(42+width)
            random=(torch.randn(2048,width,generator=generator)*torch.pow(2.,torch.randint(-6,7,(2048,1),generator=generator))).to(torch.bfloat16)
            for fixture in ('retained_proxy','stress'):
                data=capture[:,:width].repeat(2048,1) if fixture=='retained_proxy' else random
                nonzero=data[data!=0].float().abs()
                if not torch.isfinite(data).all() or (nonzero.numel() and (float(nonzero.min())<2**-32 or float(nonzero.max())>2**32)):raise ValueError('Input is outside the prospective FP32 error-bound range')
                for weighted in (False,True):
                    for batch in BATCHES:
                        x=data[:batch].contiguous().cuda();weight=learned.cuda() if weighted else None
                        torch._dynamo.mark_static(x,1)
                        if weight is not None:torch._dynamo.mark_static(weight,0)
                        ideal,low,high=reference_and_interval(x,weight,epsilon);actual=operation(x,weight,epsilon);torch.cuda.synchronize()
                        repeated=operation(x,weight,epsilon);torch.cuda.synchronize();repeat_exact=torch.equal(actual,repeated)
                        report=numerical_report(actual,ideal,low,high);values=actual.cpu();row_bytes=values[0].contiguous().view(torch.uint16).numpy().tobytes()
                        key=f'{width}:{fixture}:{weighted}';first_rows.setdefault(key,row_bytes);same_M1=row_bytes==first_rows[key]
                        scalar=[];sample=x[0].double().cpu().tolist();mean=math.fsum(v*v for v in sample)/width
                        for column in (0,1,width-1):
                            value=sample[column]/math.sqrt(mean+epsilon)
                            if weighted:value*=float(learned[column])
                            error=abs(value-float(ideal[0,column]));bound=1e-12*max(1.,abs(value))
                            if error>bound:raise ValueError('GPU FP64 reference disagrees with independent math.fsum')
                            scalar.append(dict(column=column,absolute_error=error,bound=bound))
                        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);begin.record()
                        for _ in range(10):operation(x,weight,epsilon)
                        end.record();torch.cuda.synchronize()
                        report.update(width=width,fixture=fixture,weighted=weighted,batch=batch,fixed_geometry_repeat_exact=repeat_exact,first_row_matches_M1=same_M1,
                            output_sha256=hashlib.sha256(values.contiguous().view(torch.uint16).numpy().tobytes()).hexdigest(),first_row_sha256=hashlib.sha256(row_bytes).hexdigest(),
                            warm_stream_ms_per_call=begin.elapsed_time(end)/10,independent_scalar_checks=scalar)
                        reports.append(report)
                        with (output/'cases.jsonl').open('a') as stream:stream.write(json.dumps(report)+'\n')
                        if not report['passed'] or not repeat_exact:
                            torch.save(dict(input=data[:batch],weight=learned if weighted else None,actual=values,ideal=ideal.cpu(),low=low.cpu(),high=high.cpu()),output/'first_failure.pt')
                            raise ValueError('Native normalization numerical/repeat gate failed; full failing tensors retained')
                        del x,weight,ideal,low,high,actual,repeated,values;torch.cuda.empty_cache()
    result=dict(completed=len(reports)==36,GPU_UUID=visible,GPU_name=prop.name,torch_version=torch.__version__,mode=mode,compiler_flags=dict(deterministic=config.deterministic,batch_invariant=config.batch_invariant),
        generated_kernels=metrics.generated_kernel_count,cases=reports,all_numerical_passed=all(r['passed'] for r in reports),all_first_rows_batch_invariant=all(r['first_row_matches_M1'] for r in reports),
        wall_seconds=time.monotonic()-started,max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,model_quality_qualified=False,sustained_50pct_qualified=False,scope=spec['scope'])
    if result['generated_kernels']<=0:raise ValueError('Expected actual Inductor GPU compilation')
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


def launch(spec,output):
    from gpu_queue import UUIDS
    if spec['gpu_uuid']!=UUIDS[spec['gpu']] or os.environ.get('CUDA_VISIBLE_DEVICES')!=spec['gpu_uuid']:raise ValueError('Require exact GPU lease')
    for path,digest in spec['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('Diagnostic source changed')
    image=subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()
    if image!=spec['image_id']:raise ValueError('Frozen native image changed')
    work=Path(spec['work']);work.mkdir(exist_ok=False);output.mkdir(parents=True,exist_ok=False);(work/'spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    results={};container=spec['container'];old=signal.signal(signal.SIGTERM,lambda *a:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for mode in ('native0','native1','stable0','stable1'):
            (work/mode).mkdir()
            command=['docker','run','--rm','--name',container,'--network','none','--gpus','device='+spec['gpu_uuid'],'--cpus','2','--memory','6g','--memory-swap','6g','--shm-size','512m','--pids-limit','512','--workdir','/work']
            for src,dst in [(spec['bundle'],'/code'),(spec['model'],'/model'),(spec['inputs'],'/inputs')]:command+=['--mount',f'type=bind,src={src},dst={dst},readonly']
            command+=['--mount',f'type=bind,src={work},dst=/work']
            stable=str(int(mode.startswith('stable')))
            for key,value in dict(CUDA_VISIBLE_DEVICES=spec['gpu_uuid'],PYTHONPATH='/code',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MAX_JOBS='1',TORCHINDUCTOR_COMPILE_THREADS='1',
                    TORCHINDUCTOR_DETERMINISTIC=stable,TORCHINDUCTOR_BATCH_INVARIANT=stable,TORCHINDUCTOR_CACHE_DIR='/work/'+mode+'/inductor',TRITON_CACHE_DIR='/work/'+mode+'/triton',CUDA_CACHE_PATH='/work/'+mode+'/cuda',XDG_CACHE_HOME='/work/'+mode+'/cache').items():command+=['-e',key+'='+value]
            command+=['--entrypoint','/usr/bin/python3',spec['image'],'/code/'+Path(__file__).name,'--worker','--spec','/work/spec.json','--output','/work/'+mode+'/results','--mode',mode]
            with (output/(mode+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240)
            results[mode]=json.loads((work/mode/'results/result.json').read_text())
        pairs={name:all(a['output_sha256']==b['output_sha256'] for a,b in zip(results[name+'0']['cases'],results[name+'1']['cases'],strict=True)) for name in ('native','stable')}
        complete=all(r['completed'] and r['all_numerical_passed'] for r in results.values());passed=complete and pairs['stable'] and all(results[name]['all_first_rows_batch_invariant'] for name in ('stable0','stable1'))
        result=dict(completed=complete,numerical_screen_passed=passed,cold_process_output_identity=pairs,workers=results,scope=spec['scope'],model_quality_qualified=False,sustained_50pct_qualified=False)
        (output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:
        subprocess.run(['docker','rm','-f',container],capture_output=True,timeout=15);signal.signal(signal.SIGTERM,old)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true');parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--mode',choices=('native0','native1','stable0','stable1'))
    args=parser.parse_args();spec=json.loads(args.spec.read_text());(worker(spec,args.output,args.mode) if args.worker else launch(spec,args.output))
