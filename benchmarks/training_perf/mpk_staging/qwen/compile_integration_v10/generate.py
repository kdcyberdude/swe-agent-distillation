"""Actual Task128/guarded129 CPU symbolic graph; pointers must never execute."""
import argparse,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
STAGE=ART/'mpk_staging_v5/source'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def worker(output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only codegen')
    proof=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/qwen/native_source_headers_v1.json';metadata=json.loads(proof.read_text())
    for suffix,shape in [('dt_bias',[48]),('norm.weight',[128])]:
        t=metadata['checkpoint_tensors']['model.language_model.layers.0.linear_attn.'+suffix]
        if t['dtype']!='BF16' or t['shape']!=shape:raise ValueError('Original checkpoint GDN scalar metadata changed')
    deps_path=ART/'runtime_dependencies_v2/manifest.json';deps=json.loads(deps_path.read_text())
    for name,digest in deps['files'].items():
        if sha((Path(deps['private_copy'])/name).read_bytes())!=digest:raise ValueError('Pinned private dependency changed')
    sys.path[:0]=[str(STAGE/'python'),deps['private_copy']]
    import torch
    if torch.cuda._initialized:raise ValueError('CPU import initialized CUDA')
    def forbid(*a,**kw):raise RuntimeError('Qwen CPU codegen CUDA tripwire')
    for name in ('_lazy_init','init','is_available','device_count','current_device','get_device_capability','get_device_properties','set_device'):setattr(torch.cuda,name,forbid)
    torch._C._cuda_init=forbid;torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import mirage
    from mirage.mpk.persistent_kernel import PersistentKernel
    if not Path(mirage.__file__).resolve().is_relative_to(STAGE):raise ValueError('Wrong stage5')
    r=PersistentKernel.__new__(PersistentKernel);r.__finalized__=True;r._is_compiled=False;r.target_cc=120
    r.kn_graph=mirage.KNGraph(mirage.CyKNGraph(disable_fingerprint=True))
    def tensor(name,shape,dtype):return r.new_tensor(shape,dtype=dtype,name=name)
    negatives=[]
    for k in (128,17408):
        a=tensor(f'a{k}',(5,k),mirage.uint8);w=tensor(f'w{k}',(64,k),mirage.uint8)
        sa=tensor(f'as{k}',(5,k//128),mirage.float32);sw=tensor(f'ws{k}',(1,k//128),mirage.float32);y=tensor(f'y{k}',(5,64),mirage.bfloat16)
        if k==128:
            for name,values in [('wrongactivationdtype',(y,w,sa,sw,y)),('wrongweightshape',(a,a,sa,sw,y)),('wrongscaletype',(a,w,a,sw,y))]:
                try:r.qwen_original_fp8_n64_layer(*values)
                except ValueError:negatives.append(name)
                else:raise ValueError('Actual API negative accepted: '+name)
        r.qwen_original_fp8_n64_layer(a,w,sa,sw,y)
    # BF16 bias/norm is original checkpoint variant; native loaded capture still
    # required. A_log is explicitlyFP32 in original native constructor.
    shapes=[(5,10240),(5,6240),(1,48),(1,48),(1,128),(1,8),(6,786432),(5,6144)]
    types=[mirage.bfloat16,mirage.bfloat16,mirage.float32,mirage.bfloat16,mirage.bfloat16,mirage.int32,mirage.float32,mirage.bfloat16]
    gdn=[tensor('gdn_'+str(i),s,t) for i,(s,t) in enumerate(zip(shapes,types))]
    for name,index,replacement in [('wrongcontroltype',5,gdn[3]),('wrongstatedtype',6,gdn[7]),('wrongnormshape',4,gdn[3])]:
        values=list(gdn);values[index]=replacement
        try:r.qwen_original_gdn_mtp5_layer(*values)
        except ValueError:negatives.append(name)
        else:raise ValueError('Actual GDN API negative accepted: '+name)
    r.qwen_original_gdn_mtp5_layer(*gdn)
    code=r.kn_graph.generate_task_graph(num_gpus=1,my_gpu_id=0);graph=json.loads(code['json_file'])
    counts={n:sum(t['task_type']==n for t in graph['all_tasks']) for n in (128,129)}
    if counts!={128:2,129:1}:raise ValueError('Exact registered Task128/129 graph missing')
    output.mkdir(exist_ok=False,parents=True);(output/'qwen_tasks.cu').write_text(code['cuda_code']);(output/'qwen_tasks_task_graph.json').write_text(code['json_file'])
    paths=[Path(__file__),proof,deps_path,Path(mirage.core.__file__),STAGE/'python/mirage/mpk/persistent_kernel.py',STAGE/'src/kernel/task_register.cc',STAGE/'src/kernel/runtime.cc',STAGE/'src/kernel/graph.cc',STAGE/'include/mirage/persistent_kernel/runtime_header.h',STAGE/'include/mirage/persistent_kernel/persistent_kernel.cuh',STAGE/'include/mirage/persistent_kernel/tasks/ampere/qwen_original_gdn.cuh',STAGE/'include/mirage/persistent_kernel/tasks/ampere/qwen_original_fp8.cuh']
    result=dict(CPU_only=True,CUDA_tripwire=True,CUDA_initialized=torch.cuda._initialized,Tensor_payload_bytes_loaded=0,symbolic=True,never_execute_symbolic_buffers=True,Task_counts=counts,actual_API_negatives_passed=negatives,compact_state_slots=6,control_contents='UNINITIALIZED symbolicmetadataonly; actual control upload/nativeMTP5 capture required',native_dtype_variant=dict(dt_bias='checkpointBF16; actual loadedcapture stillrequired',norm='checkpointBF16; actual loadedcapture stillrequired',A_log='FP32 explicitnativeconstructor'),source_sha256={str(p):sha(p.read_bytes()) for p in paths},generated_sha256={p.name:sha(p.read_bytes()) for p in output.iterdir() if p.is_file()})
    (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')

def supervisor(output,report):
    env=os.environ|dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1')
    command=[sys.executable,str(Path(__file__).resolve()),'worker','--output',str(output)]
    began=time.monotonic();peak=0;aggregate_peak=0;reason=None
    outpath=report.with_suffix('.stdout.txt');errpath=report.with_suffix('.stderr.txt')
    with outpath.open('wb') as out,errpath.open('wb') as err:
        process=subprocess.Popen(command,env=env,stdout=out,stderr=err,start_new_session=True)
        while process.poll() is None:
            try:
                status=Path(f'/proc/{process.pid}/status').read_text()
                rss=int(next(line.split()[1] for line in status.splitlines() if line.startswith('VmRSS:')))*1024
                peak=max(peak,rss)
                parent=Path(f'/proc/{os.getpid()}/status').read_text()
                parent_rss=int(next(line.split()[1] for line in parent.splitlines() if line.startswith('VmRSS:')))*1024
                aggregate_peak=max(aggregate_peak,rss+parent_rss)
            except (OSError,StopIteration):pass
            if aggregate_peak>2*1024**3 or time.monotonic()-began>45:
                reason='RSS_limit' if aggregate_peak>2*1024**3 else 'wall_limit';os.killpg(process.pid,signal.SIGKILL);break
            time.sleep(.025)
        code=process.wait(timeout=5)
    result=dict(command=command,returncode=code,termination_reason=reason,wall_seconds=time.monotonic()-began,
        max_observed_child_RSS_bytes=peak,max_observed_aggregate_RSS_bytes=aggregate_peak,
        aggregate_RSS_scope='SingleCPUexportchild plus stdlib supervisor; no model/worker subprocesses are created.',
        CPU_affinity=sorted(os.sched_getaffinity(0)),RSS_limit_bytes=2*1024**3,wall_limit_seconds=45,
        CUDA_VISIBLE_DEVICES='',source_sha256={str(Path(__file__)):sha(Path(__file__).read_bytes())},output=str(output))
    report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if code or reason:raise SystemExit(code or 1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['worker','supervisor']);p.add_argument('--output',type=Path,required=True);p.add_argument('--report',type=Path)
    a=p.parse_args();worker(a.output) if a.mode=='worker' else supervisor(a.output,a.report)
