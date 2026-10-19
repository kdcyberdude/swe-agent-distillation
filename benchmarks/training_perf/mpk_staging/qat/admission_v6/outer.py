"""Primary-only bounded QAT operation screen; CPU imports never touch CUDA."""
from pathlib import Path
import argparse,hashlib,json,os,signal,subprocess,sys
UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate(path,expected):
 if sha(path)!=expected:raise ValueError('QAT admission spec changed')
 s=json.loads(Path(path).read_text())
 if not s['frozen'] or s['GPU_uuid']!=UUID or s['image_id']!=IMAGE or s['resources']!={'GPUs':1,'CPU_cores':8,'RAM_bytes':17179869184,'timeout_seconds':300}:raise ValueError('Original bounded QAT GPU1 screen required')
 for p,d in s['source_sha256'].items():
  if sha(p)!=d:raise ValueError('Pinned QAT source/input changed: '+p)
 r=json.loads(Path(s['resource_audit']).read_text());stage=s['stage_root']
 if not r['completed'] or not r['GPU_admission_allowed'] or r['stage_root']!=stage or r['image_id']!=IMAGE or r['arch']!=120 or r['configuration']!={'workers':4,'local':4,'remote':0,'cutlass':False,'target':120,'mode':'onepass','max_num_batched_requests':1,'max_num_batched_tokens':1,'max_tokens_per_request':1,'max_num_pages':1024,'max_seq_length':32768,'kv_groups':1,'qat':True}:raise ValueError('Exact QAT-specific worker resource proof required')
 if r['total_shared_per_block_bytes']!=r['worker_static_shared_bytes']+r['dynamic_shared_bytes'] or r['total_shared_per_block_bytes']>min(r['per_block_limit_bytes'],99*1024):raise ValueError('Actual QAT whole worker shared-memory limit')
 for p,d in r['source_sha256'].items():
  if s['source_sha256'].get(p)!=d:raise ValueError('Resource proof source not admitted: '+p)
 image=json.loads(Path(s['image_import_audit']).read_text());imported=json.loads(image['stdout'].strip().splitlines()[-1]);runtime=json.loads(Path(s['runtime_spec_path']).read_text())
 if image['returncode'] or image['GPU_jobs'] or image['model_startups'] or imported['CUDA_calls'] or imported['extension_sha256']!=runtime['source_sha256'][runtime['stage_extension_path']]:raise ValueError('Exact stage4 image import proof required')
 if runtime['role']!='qat-two-tile' or runtime['num_workers']!=4 or runtime['num_local_schedulers']!=4 or runtime['num_remote_schedulers'] or runtime['use_cutlass_kernel']:raise ValueError('Actual QAT factory geometry/backend changed')
 return s

def command(s,path,digest):
 c=['docker','run','--rm','--name',s['container_name'],'--network','none','--gpus','device='+UUID,'--cpus','8','--memory','16g','--shm-size','2g']
 env={'CUDA_VISIBLE_DEVICES':UUID,'ADK_MPK_ADMITTED':s['queue_label'],'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MAX_JOBS':'1','TORCHINDUCTOR_COMPILE_THREADS':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONPATH':':'.join(s['python_paths'])}
 for key in ('TMPDIR','XDG_CACHE_HOME','CUDA_CACHE_PATH','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR'):env[key]=str(Path(s['run_root'])/'cache'/key)
 for k,v in env.items():c+=['-e',k+'='+v]
 for row in s['mounts']:c+=['--mount','type=bind,source='+row['source']+',target='+row['target']+(',readonly' if row['readonly'] else '')]
 c+=['--entrypoint','/usr/bin/timeout',IMAGE,'--signal=TERM','--kill-after=15s','300s','/usr/bin/python3',s['screen_path'],'--spec',str(path),'--expected-spec-sha256',digest,'--output',s['output_dir']]
 return c

def run(path,digest):
 s=validate(path,digest)
 if os.environ.get('ADK_MPK_ADMITTED')!=s['queue_label'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID:raise PermissionError('Primary queue admission required; no GPU6')
 root=Path(s['run_root']);root.mkdir(parents=True,exist_ok=False)
 for key in ('TMPDIR','XDG_CACHE_HOME','CUDA_CACHE_PATH','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR'):(root/'cache'/key).mkdir(parents=True)
 cmd=command(s,path,digest);(root/'launch.json').write_text(json.dumps({'command':cmd,'qualified':False},indent=2)+'\n')
 def stop(signum,frame):raise SystemExit(128+signum)
 old=signal.signal(signal.SIGTERM,stop)
 try:subprocess.run(cmd,check=True,timeout=330)
 finally:
  subprocess.run(['docker','rm','-f',s['container_name']],check=False,timeout=20,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  signal.signal(signal.SIGTERM,old)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--expected-spec-sha256',required=True);a=p.parse_args();run(a.spec,a.expected_spec_sha256)
