"""Actual stage4 Task126 symbolic CPU codegen; generated pointers must never execute."""
import argparse,hashlib,json,os,signal,struct,subprocess,sys,time
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
STAGE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v4/source')
TINY=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/tiny_original_inputs_v3')
def sha(raw):return hashlib.sha256(raw).hexdigest()
def worker(output):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    manifest_path=TINY/'manifest.json';raw=manifest_path.read_bytes();manifest=json.loads(raw)
    if sha(raw)!='e55b700ed5bb9c438b07e597ff38bc728f07663a125f06a94a0a804bf5c68491':raise ValueError('Original tiny metadata changed')
    deps_path=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/runtime_dependencies_v2/manifest.json')
    deps=json.loads(deps_path.read_text())
    for name,digest in deps['files'].items():
        if sha((Path(deps['private_copy'])/name).read_bytes())!=digest:raise ValueError('Pinned private CPU dependency changed')
    sys.path[:0]=[str(STAGE/'python'),deps['private_copy']]
    import torch
    if torch.cuda._initialized:raise ValueError('CPU import initialized CUDA')
    def forbid(*args,**kwargs):raise RuntimeError('CPU-only Task126 codegen CUDA tripwire')
    for name in ('_lazy_init','init','is_available','device_count','current_device','get_device_capability','get_device_properties','set_device'):setattr(torch.cuda,name,forbid)
    torch._C._cuda_init=forbid;torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import mirage
    from mirage.mpk.persistent_kernel import PersistentKernel
    if not Path(mirage.__file__).resolve().is_relative_to(STAGE):raise ValueError('Wrong stage4 source import')
    r=PersistentKernel.__new__(PersistentKernel);r.__finalized__=True;r._is_compiled=False;r.target_cc=120
    r.kn_graph=mirage.KNGraph(mirage.CyKNGraph(disable_fingerprint=True))
    def tensor(name,record):
        dtype={'BF16':mirage.bfloat16,'I32':mirage.int32}[record['dtype']]
        return r.new_tensor(tuple(record['shape']),dtype=dtype,name=name)
    activation=tensor('original_qat_activation',manifest['activation'])
    for i,tile in enumerate(manifest['tiles']):
        w=tensor(f'original_qat_tile{i}_packed',tile['files']['packed']);s=tensor(f'original_qat_tile{i}_scales',tile['files']['scales'])
        y=r.new_tensor((1,64),dtype=mirage.bfloat16,name=f'original_qat_tile{i}_output')
        r.gemma31b_original_qat_tile_layer(activation,w,s,y)
    code=r.kn_graph.generate_task_graph(num_gpus=1,my_gpu_id=0)
    output.mkdir(parents=True,exist_ok=False);(output/'qat_two_tiles.cu').write_text(code['cuda_code']);(output/'qat_two_tiles_task_graph.json').write_text(code['json_file'])
    graph=json.loads(code['json_file']);actual=[t for t in graph['all_tasks'] if t['task_type']==126]
    if len(actual)!=2 or any(len(t['inputs'])!=3 or len(t['outputs'])!=1 for t in actual):raise ValueError('Actual two Task126 variants required')
    sources=[Path(__file__),deps_path,manifest_path,STAGE/'python/mirage/mpk/persistent_kernel.py',Path(mirage.core.__file__),STAGE/'src/kernel/task_register.cc',STAGE/'src/kernel/graph.cc',STAGE/'include/mirage/persistent_kernel/runtime_header.h',STAGE/'include/mirage/persistent_kernel/persistent_kernel.cuh',STAGE/'include/mirage/persistent_kernel/tasks/ampere/gemma31b_qat_tile.cuh']
    receipt=dict(CPU_only=True,CUDA_tripwire=True,CUDA_initialized=torch.cuda._initialized,Torch_CPU_threads=torch.get_num_threads(),CPU_affinity=sorted(os.sched_getaffinity(0)),symbolic=True,actual_native_weights_bound=False,tensor_payload_bytes_loaded=0,runtime_constructor='__new__ metadata only; shared factory geometry1GPU/B1/ONEPASS supplied at actual runtime',Task126_count=2,task_count=len(graph['all_tasks']),source_sha256={str(p):sha(p.read_bytes()) for p in sources},generated_sha256={p.name:sha(p.read_bytes()) for p in output.iterdir() if p.is_file()})
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))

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
