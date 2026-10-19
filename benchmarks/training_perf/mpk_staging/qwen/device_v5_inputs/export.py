"""Bounded original Qwen FP8 input/range export; no model or CUDA runtime."""
import argparse,hashlib,json,os,struct,subprocess,sys,time,signal
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
PREP=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
CAP=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-mirage-functional-shard11-native030-20261016-v2/worker/generation/actual_inputs/gpu-ef79a5da-b848-4f9d-0757-fef2c475b445/target_language_model.model.layers.0.mlp.down_proj_m5.pt'
MODEL=Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/models/Qwen3.8-27B-FP8/layers-0.safetensors')
def sha(b):return hashlib.sha256(b).hexdigest()
def worker(output):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    proof=json.loads((PREP/'mpk_cpu/qwen/native_source_headers_v1.json').read_text())
    capture_sha=sha(CAP.read_bytes());output.mkdir(parents=True,exist_ok=False)
    import torch
    assert not torch.cuda._initialized
    def forbid(*a,**kw):raise RuntimeError('CPU export CUDA tripwire')
    torch.cuda._lazy_init=forbid;torch.cuda.init=forbid;torch.cuda.set_device=forbid;torch._C._cuda_init=forbid
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    data=torch.load(CAP,weights_only=True,map_location='cpu',mmap=True)
    a,sa=data['a'],data['a_scale']
    assert a.device.type=='cpu' and a.dtype==torch.float8_e4m3fn and tuple(a.shape)==(5,17408)
    assert sa.device.type=='cpu' and sa.dtype==torch.float32 and tuple(sa.shape)==(5,136)
    assert torch.isfinite(a.float()).all() and torch.isfinite(sa).all() and (sa>0).all()
    before=MODEL.stat();files={};ranges={}
    def save(name,raw,shape,dtype):
        (output/name).write_bytes(raw);files[name]=dict(shape=shape,dtype=dtype,bytes=len(raw),sha256=sha(raw))
    with MODEL.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0];assert length<32*1024*1024
        header_raw=f.read(length);assert sha(header_raw)==proof['header_sha256'][str(MODEL)]
        header=json.loads(header_raw);base=8+length;prefix='model.language_model.layers.0.mlp.down_proj.'
        w,ws=header[prefix+'weight'],header[prefix+'weight_scale_inv']
        for suffix,record in [('weight',w),('weight_scale_inv',ws)]:
            assert record=={k:v for k,v in proof['checkpoint_tensors'][prefix+suffix].items() if k!='file'}
        assert w['dtype']=='F8_E4M3' and w['shape']==[5120,17408]
        assert ws['dtype']=='BF16' and ws['shape']==[40,136]
        for k in (128,17408):
            kg=k//128
            save(f'a_k{k}.bin',a[:,:k].contiguous().view(torch.uint8).numpy().tobytes(),[5,k],'F8_E4M3')
            save(f'as_k{k}.bin',sa[:,:kg].contiguous().numpy().tobytes(),[5,kg],'F32')
            values=[];source=[]
            for n in range(64):
                offset=base+w['data_offsets'][0]+n*17408;f.seek(offset);raw=f.read(k);assert len(raw)==k
                values.append(raw);source.append(dict(offset=offset,bytes=k,sha256=sha(raw)))
            save(f'w_k{k}.bin',b''.join(values),[64,k],'F8_E4M3');ranges[f'w_k{k}.bin']=source
            offset=base+ws['data_offsets'][0];f.seek(offset);raw=f.read(kg*2);assert len(raw)==kg*2
            save(f'ws_original_k{k}.bf16',raw,[1,kg],'BF16');ranges[f'ws_original_k{k}.bf16']=[dict(offset=offset,bytes=len(raw),sha256=sha(raw))]
            promoted=b''.join(struct.pack('<I',v[0]<<16) for v in struct.iter_unpack('<H',raw))
            save(f'ws_native_k{k}.f32',promoted,[1,kg],'F32')
    after=MODEL.stat();identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
    assert identity(before)==identity(after) and not torch.cuda._initialized
    report_path=CAP.parent/'report.json';report=json.loads(report_path.read_text())
    binding=next(r for r in report['layers'] if r['name']=='target:language_model.model.layers.0.mlp.down_proj:m5')
    result=dict(CPU_only=True,CUDA_tripwire=True,CUDA_initialized=False,full_model_weights_loaded=False,full_checkpoint_hash_computed=False,
      capture=dict(path=str(CAP),sha256=capture_sha,shape=list(a.shape),a_dtype=str(a.dtype),a_scale_dtype=str(sa.dtype),weights_only=True,map_location='cpu',mmap=True),
      checkpoint=dict(path=str(MODEL),identity=identity(before),header_sha256=sha(header_raw)),files=files,original_ranges=ranges,
      retained_binding=dict(report=str(report_path),report_sha256=sha(report_path.read_bytes()),hits=report['hits'][binding['name']],weight=binding['weight'],native_BF16_identical=binding['native_BF16_identical']),
      scale_contract='Checkpoint BF16 weight_scale_inv promoted exactly to native FP32; original bytes retained separately. No requantization.',
      source_sha256={str(Path(__file__)):sha(Path(__file__).read_bytes()),str(PREP/'mpk_cpu/qwen/native_source_headers_v1.json'):sha((PREP/'mpk_cpu/qwen/native_source_headers_v1.json').read_bytes())})
    (output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')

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
            if aggregate_peak>1024**3 or time.monotonic()-began>30:
                reason='RSS_limit' if aggregate_peak>1024**3 else 'wall_limit';os.killpg(process.pid,signal.SIGKILL);break
            time.sleep(.025)
        code=process.wait(timeout=5)
    result=dict(command=command,returncode=code,termination_reason=reason,wall_seconds=time.monotonic()-began,
        max_observed_child_RSS_bytes=peak,max_observed_aggregate_RSS_bytes=aggregate_peak,
        aggregate_RSS_scope='SingleCPUexportchild plus stdlib supervisor; no model/worker subprocesses are created.',
        CPU_affinity=sorted(os.sched_getaffinity(0)),RSS_limit_bytes=1024**3,wall_limit_seconds=30,
        CUDA_VISIBLE_DEVICES='',source_sha256={str(Path(__file__)):sha(Path(__file__).read_bytes())},output=str(output))
    report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if code or reason:raise SystemExit(code or 1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['worker','supervisor']);p.add_argument('--output',type=Path,required=True);p.add_argument('--report',type=Path)
    a=p.parse_args();worker(a.output) if a.mode=='worker' else supervisor(a.output,a.report)
