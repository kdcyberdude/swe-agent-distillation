"""Actual MPK full-K metadata graph preparation, never executable bindings."""
import argparse,hashlib,json,os,signal,struct,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
V11=HERE.parent.parent/'full_projection_integration_v11'
TINY=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/tiny_original_inputs_v3/manifest.json')
def sha(raw):return hashlib.sha256(raw).hexdigest()
def verify_original_metadata():
    raw=TINY.read_bytes()
    if sha(raw)!='e55b700ed5bb9c438b07e597ff38bc728f07663a125f06a94a0a804bf5c68491':raise ValueError('Original metadata receipt changed')
    meta=json.loads(raw)
    if meta['capture']['original_shape']!=[1,21504] or meta['capture']['dtype']!='torch.bfloat16':raise ValueError('Original retained full-K input configuration differs')
    checkpoint=Path(meta['source_checkpoint']['path'])
    with checkpoint.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0]
        if length!=meta['source_checkpoint']['header_bytes']:raise ValueError('Original checkpoint header length changed')
        header_raw=f.read(length)
    if sha(header_raw)!=meta['source_checkpoint']['header_sha256']:raise ValueError('Original header hash changed')
    header=json.loads(header_raw);prefix='model.language_model.layers.15.mlp.down_proj'
    if header[prefix+'.weight_packed']['shape']!=[5376,2688] or header[prefix+'.weight_packed']['dtype']!='I32' or header[prefix+'.weight_scale']['shape']!=[5376,672] or header[prefix+'.weight_scale']['dtype']!='BF16':raise ValueError('Original QAT full projection metadata changed')
    return meta,length,header_raw
def worker(stage,output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Explicit CPU-only environment required')
    meta,length,header_raw=verify_original_metadata()
    deps_path=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/runtime_dependencies_v2/manifest.json');deps=json.loads(deps_path.read_text())
    for name,digest in deps['files'].items():
        if sha((Path(deps['private_copy'])/name).read_bytes())!=digest:raise ValueError('Pinned private CPU dependency changed')
    sys.path[:0]=[str(stage/'python'),deps['private_copy'],str(HERE.parent),str(V11)]
    import torch
    if torch.cuda._initialized:raise ValueError('CPU import initialized CUDA')
    def forbid(*args,**kwargs):raise RuntimeError('CPU-only full-K metadata codegen CUDA tripwire')
    for name in ('_lazy_init','init','is_available','device_count','current_device','get_device_capability','get_device_properties','set_device'):setattr(torch.cuda,name,forbid)
    torch._C._cuda_init=forbid;torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import mirage
    from mirage.mpk.persistent_kernel import PersistentKernel
    from plan import prepare,lower
    from audit import audit
    if not Path(mirage.__file__).resolve().is_relative_to(stage) or not Path(mirage.core.__file__).resolve().is_relative_to(stage):raise ValueError('Wrong actual staged module/extension')
    r=PersistentKernel.__new__(PersistentKernel);r.__finalized__=True;r._is_compiled=False;r.target_cc=120;r._qat_symbolic_codegen_only=True
    r.kn_graph=mirage.KNGraph(mirage.CyKNGraph(disable_fingerprint=True))
    p=prepare(5376,21504,170,101376,symbolic=True);rows,cap=p['partials']['shape'];tn=p['config']['thread_N']
    def new(name,shape,dtype):return r.new_tensor(tuple(shape),dtype=dtype,name=name)
    a=new('qat_A',(1,21504),mirage.bfloat16);b=new('qat_B_original_repacked',(1344,10752),mirage.int32);s=new('qat_scales_original_permuted',(672,5376),mirage.bfloat16);y=new('qat_output',(1,5376),mirage.bfloat16);partials=new('qat_partials',(rows,cap),mirage.float32);reduced=new('qat_reduced',(84,cap),mirage.float32)
    expected=lower(r,p,a,b,s,y,partials,reduced)
    generated=r.kn_graph.generate_task_graph(num_gpus=1,my_gpu_id=0)
    output.mkdir(parents=True,exist_ok=False);(output/'qat_fullK.cu').write_text(generated['cuda_code']);(output/'qat_fullK_task_graph.json').write_text(generated['json_file']);(output/'symbolic_plan.json').write_text(json.dumps(p,indent=2)+'\n')
    graph=json.loads(generated['json_file']);result=audit(graph,p);(output/'graph_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    sources=[Path(__file__),HERE.parent/'audit.py',HERE.parent/'metadata.py',V11/'plan.py',V11/'codegen_cpu/audit.py',TINY,deps_path,stage/'python/mirage/mpk/persistent_kernel.py',Path(mirage.core.__file__),stage/'src/kernel/task_register.cc',stage/'src/kernel/graph.cc',stage/'src/kernel/runtime.cc',stage/'include/mirage/persistent_kernel/runtime_header.h',stage/'include/mirage/persistent_kernel/tasks/ampere/gemma31b_native_cta_rows_v11.cuh',stage/'include/mirage/persistent_kernel/tasks/ampere/gemma31b_native_epilogue_v11.cuh']
    receipt=dict(CPU_only=True,CUDA_tripwire=True,CUDA_initialized=torch.cuda._initialized,Torch_CPU_threads=torch.get_num_threads(),CPU_affinity=sorted(os.sched_getaffinity(0)),symbolic=True,NEVER_EXECUTE_GENERATED_BINDINGS=True,actual_native_dispatch_observed=False,actual_native_weights_bound=False,tensor_payload_bytes_loaded=0,checkpoint_header_bytes_read=length,original_header_sha256=sha(header_raw),runtime_constructor='__new__ metadataonly; no constructor/device allocation/nativepayload',expected_tasks=expected,audit=result,source_sha256={str(x):sha(x.read_bytes()) for x in sources},generated_sha256={x.name:sha(x.read_bytes()) for x in output.iterdir() if x.is_file()})
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
def supervisor(stage,output,report):
    env=os.environ|dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1')
    command=[sys.executable,str(Path(__file__).resolve()),'worker','--stage',str(stage),'--output',str(output)];began=time.monotonic();peak=0;reason=None
    with report.with_suffix('.stdout.txt').open('wb') as out,report.with_suffix('.stderr.txt').open('wb') as err:
        process=subprocess.Popen(command,env=env,stdout=out,stderr=err,start_new_session=True)
        while process.poll() is None:
            try:
                def rss(pid):return int(next(x.split()[1] for x in Path(f'/proc/{pid}/status').read_text().splitlines() if x.startswith('VmRSS:')))*1024
                peak=max(peak,rss(process.pid)+rss(os.getpid()))
            except(OSError,StopIteration):pass
            if peak>2*1024**3 or time.monotonic()-began>45:reason='RSS_limit' if peak>2*1024**3 else 'wall_limit';os.killpg(process.pid,signal.SIGKILL);break
            time.sleep(.025)
        code=process.wait(timeout=5)
    result=dict(command=command,returncode=code,termination_reason=reason,wall_seconds=time.monotonic()-began,max_observed_aggregate_RSS_bytes=peak,CPU_affinity=sorted(os.sched_getaffinity(0)),RSS_limit_bytes=2*1024**3,wall_limit_seconds=45,CUDA_VISIBLE_DEVICES='',source_sha256={str(Path(__file__)):sha(Path(__file__).read_bytes())},output=str(output));report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if code or reason:raise SystemExit(code or 1)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['worker','supervisor']);p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--report',type=Path);a=p.parse_args();worker(a.stage.resolve(),a.output) if a.mode=='worker' else supervisor(a.stage.resolve(),a.output,a.report)
