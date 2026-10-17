"""Primary-admitted native-only passive capture. CPU import has no device calls."""
from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json,os,signal,subprocess,time
PHYSICAL=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4','GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','GPU-ef79a5da-b848-4f9d-0757-fef2c475b445','GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7','GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c','GPU-1738707b-dfa6-96df-839a-a291d4272011']
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def read_spec(path,digest):
 if sha(path)!=digest:raise ValueError('Native capture spec changed')
 s=json.loads(Path(path).read_text())
 if s['image_id']!=IMAGE or set(s['serving_gpu_uuids'])!=set(PHYSICAL) or len(s['serving_gpu_uuids'])!=6 or s['resources']!={'CPU':16,'RAM_GiB':64,'timeout_seconds':600}:raise ValueError('Bounded original exclusive GPUs0-5 capture required')
 for p,d in s['source_sha256'].items():
  if sha(p)!=d:raise ValueError('Pinned native input/source changed: '+p)
 for p,identity in s['model_file_identity'].items():
  st=Path(p).stat()
  if [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]!=identity:raise ValueError('Previously verified original model file identity changed')
 prepared=json.loads(Path(s['model_prepare_path']).read_text())
 if not prepared['verified']:raise ValueError('Original official model preparation proof required')
 data=json.loads(Path(s['input_path']).read_text());c=data['config'];expected=dict(s['original_engine_config']);expected['worker_cls']='worker.NativeMTPGDNObserver'
 if c!=expected or data['seeds']!=[42,43] or data['chat_template_kwargs']!={'enable_thinking':True,'reasoning_effort':'xhigh','preserve_thinking':True}:raise ValueError('Original native quality config/seeds/template required')
 if (c['dtype'],c['kv_cache_dtype'],c['mamba_ssm_cache_dtype'],c['max_model_len'],c['seed'],c['enable_prefix_caching'],c['enforce_eager'],c['async_scheduling'],c['tensor_parallel_size'],c['pipeline_parallel_size'])!=('bfloat16','auto','float32',32768,42,False,True,True,1,6) or c['speculative_config']!={'method':'mtp','num_speculative_tokens':4}:raise ValueError('Original precision/state/KV/xhigh/MTP4 required')
 for seed in (42,43):
  rows=data['requests'][str(seed)]
  if [r['index'] for r in rows]!=[11,43,75,107,139,171]:raise ValueError('Original first shard11 native batch required')
  for r in rows:
   policy=dict(temperature=1.,top_p=.95,top_k=20,min_p=0.,presence_penalty=0.,repetition_penalty=1.,seed=seed,max_tokens=min(8192,32768-len(r['prompt_token_ids'])))
   if r['sampling']!=policy or r['dataset']!='gsm8k' or not r['prompt_token_ids'] or any(type(t)is not int for t in r['prompt_token_ids']):raise ValueError('Original prompt IDs/natural sampling/cap changed')
 return s,data

def compare(actual,expected,historical=False):
 for key in ('token_ids','finish_reason'):
  if actual[key]!=expected[key]:raise ValueError('Native control differs: '+key)
 if actual['text']!=(expected['raw_text'] if historical else expected['text']):raise ValueError('Native raw text differs')
 if not historical and actual['stop_reason']!=expected['stop_reason']:raise ValueError('Native natural stopping reason differs')

def mtp_delta(before,after):
 names=('vllm:spec_decode_num_draft_tokens','vllm:spec_decode_num_accepted_tokens','vllm:spec_decode_num_drafts')
 scalar=lambda rows,name:sum(r['value'] for r in rows if r['name']==name)
 result={n:scalar(after,n)-scalar(before,n) for n in names};drafted,accepted=(result[n] for n in names[:2])
 if drafted<=0 or not 0<=accepted<=drafted:raise ValueError('Actual trained MTP proposal/acceptance work required')
 positions=[r['values'] for r in after if r['name']=='vllm:spec_decode_num_accepted_tokens_per_pos']
 if not positions or any(len(r)!=4 for r in positions):raise ValueError('All four trained draft positions required')
 result['accepted_fraction']=accepted/drafted;return result

def command(s,path,digest):
 cmd=['docker','run','--rm','--name',s['container_name'],'--network','none','--gpus','"device='+','.join(s['serving_gpu_uuids'])+'"','--cpus','16','--memory','64g','--shm-size','16g']
 env={'CUDA_VISIBLE_DEVICES':','.join(s['serving_gpu_uuids']),'ADK_MPK_ADMITTED':s['queue_label'],'PYTHONPATH':s['bundle'],'VLLM_ENABLE_V1_MULTIPROCESSING':'0','VLLM_WORKER_MULTIPROC_METHOD':'spawn','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MAX_JOBS':'1','TORCHINDUCTOR_COMPILE_THREADS':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
 for k,v in env.items():cmd+=['-e',k+'='+v]
 for m in s['mounts']:cmd+=['--mount','type=bind,source='+m['source']+',target='+m['target']+(',readonly' if m['readonly'] else '')]
 cmd+=['--entrypoint','/usr/bin/timeout',IMAGE,'--signal=TERM','--kill-after=15s','600s','/usr/bin/python3',str(Path(s['bundle'])/'controller.py'),'worker','--spec',str(path),'--spec-sha256',digest]
 return cmd

def outer(args):
 s,data=read_spec(args.spec,args.spec_sha256)
 if os.environ.get('ADK_MPK_ADMITTED')!=s['queue_label'] or os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=PHYSICAL:raise PermissionError('Primary exclusive six-GPU queue admission required')
 root=Path(s['run_root']);root.mkdir(parents=True,exist_ok=False)
 import shutil
 manifest=json.loads(Path(s['cache_manifest']).read_text());seed=Path(s['cache_seed'])
 if manifest['image_id']!=IMAGE:raise ValueError('Native cache image differs')
 for row in manifest['files']:
  relative=Path(row['relative'])
  if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe cache path')
  source=seed/'cache'/relative
  if source.is_symlink() or source.stat().st_size!=row['bytes'] or sha(source)!=row['sha256']:raise ValueError('Closed native cache bytes differ')
  target=root/'cache'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
 write(root/'cache_reuse.json',{'files':len(manifest['files']),'private_copy':True,'image_id':IMAGE})
 cmd=command(s,args.spec,args.spec_sha256);write(root/'launch.json',{'command':cmd,'qualified':False})
 def stop(signum,frame):raise SystemExit(128+signum)
 old=signal.signal(signal.SIGTERM,stop)
 try:subprocess.run(cmd,check=True,timeout=630)
 finally:
  subprocess.run(['docker','rm','-f',s['container_name']],check=False,timeout=20,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);signal.signal(signal.SIGTERM,old)

def worker(args):
 s,data=read_spec(args.spec,args.spec_sha256)
 if os.environ.get('ADK_MPK_ADMITTED')!=s['queue_label'] or os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=s['serving_gpu_uuids']:raise PermissionError('Primary admitted original serving UUID order required')
 root=Path(s['run_root']);out=root/'generation';out.mkdir(exist_ok=False);ipc=out/'ipc';ipc.mkdir()
 os.environ.update(TMPDIR=str(ipc),VLLM_RPC_BASE_PATH=str(ipc),VLLM_CACHE_ROOT=str(root/'cache/vllm'),TRITON_CACHE_DIR=str(root/'cache/triton'),CUDA_CACHE_PATH=str(root/'cache/cuda'),TORCHINDUCTOR_CACHE_DIR=str(root/'cache/inductor'),FLASHINFER_WORKSPACE_BASE=str(root/'cache/flashinfer'))
 from vllm import LLM,SamplingParams
 references=json.loads(Path(s['reference_path']).read_text());llm=LLM(**data['config']);fresh={};phases={};closed=False
 try:
  identity=llm.collective_rpc('native_capture_identity');write(out/'native_identity.json',identity)
  if len(identity)!=6 or [r['uuid'] for r in identity]!=s['serving_gpu_uuids'] or [r['rank'] for r in identity]!=list(range(6)) or any(r['native_source_sha256']!=s['native_source_sha256'] for r in identity):raise ValueError('Actual native source/placement identity differs')
  with (out/'outputs.jsonl').open('w') as stream:
   for phase in ('unarmed','armed','after'):
    if phase=='armed':write(out/'arm.json',llm.collective_rpc('native_capture_arm'))
    phase_rows={}
    for seed in (42,43):
     rows=data['requests'][str(seed)];llm.collective_rpc('native_capture_phase',args=(seed,));before=[asdict(m) for m in llm.get_metrics()];started=time.monotonic()
     # Only original public token IDs and unchanged sampling enter inference.
     replies=llm.generate([{'prompt_token_ids':r['prompt_token_ids']} for r in rows],[SamplingParams(**r['sampling']) for r in rows],use_tqdm=False)
     after=[asdict(m) for m in llm.get_metrics()]
     if len(replies)!=6:raise ValueError('Incomplete native batch')
     actual=[]
     for request,reply in zip(rows,replies,strict=True):
      if len(reply.outputs)!=1 or list(reply.prompt_token_ids)!=request['prompt_token_ids']:raise ValueError('Changed actual native input/output arity')
      value=reply.outputs[0];metrics=asdict(reply.metrics) if reply.metrics is not None else None
      row={'dataset':request['dataset'],'index':request['index'],'seed':seed,'phase':phase,'token_ids':list(value.token_ids),'text':value.text,'finish_reason':value.finish_reason,'stop_reason':value.stop_reason,'metrics':metrics,'num_cached_tokens':reply.num_cached_tokens}
      stream.write(json.dumps(row)+'\n');stream.flush()
      if not metrics or metrics['is_corrupted'] or metrics['num_preemptions'] or reply.num_cached_tokens not in (None,0) or not 1<=len(row['token_ids'])<=request['sampling']['max_tokens']:raise ValueError('Native corruption/preemption/cache/work gate failed')
      key=str(seed)+':'+str(request['index']);compare(row,references[key],True)
      if phase=='unarmed':fresh[key]=row
      else:compare(row,fresh[key])
      actual.append(row)
     phase_rows[str(seed)]={'responses':len(actual),'seconds':time.monotonic()-started,'mtp':mtp_delta(before,after)};write(out/'phase_progress.json',{'phase':phase,'seeds':phase_rows,'qualified':False})
    phases[phase]=phase_rows
    if phase=='armed':write(out/'capture_reports.json',llm.collective_rpc('native_capture_finish',args=(str(out/'snapshots'),)))
  closed=True;write(out/'completion.json',{'completed':True,'native_controls_exact':True,'unarmed_armed_after_equal':True,'seeds':[42,43],'natural_caps_unchanged':True,'phases':phases,'candidate_operations_executed':False,'qualified':False,'scope':'Native-only passive input/state capture. Not Mirage operation/model/MTP integration or performance/fullquality qualification.'})
 except BaseException as e:write(out/'failure.json',{'type':type(e).__name__,'error':str(e),'qualified':False,'phases_completed':list(phases)});raise
 finally:
  if not closed:write(out/'partial_phases.json',phases)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('outer','worker'));p.add_argument('--spec',type=Path,required=True);p.add_argument('--spec-sha256',required=True);a=p.parse_args();{'outer':outer,'worker':worker}[a.mode](a)
