"""Bounded actual nativeMP0 control→E2B MPK development screen.

Import, read_spec and build_command are CPU-only. Outer run is invoked only by
primary GPU queue admission; worker starts actual original LLM after all gates.
"""
import argparse,copy,json,os,signal,subprocess,sys,time,uuid
from dataclasses import asdict
from pathlib import Path
from gates import UUID,IMAGE,sha,write,read_spec,PrefixCheckedStep,compare_native_target


def build_command(spec,spec_path,spec_sha):
 output=Path(spec['output_dir']).resolve();bundle=Path(spec['bundle']).resolve()
 cmd=['docker','run','--rm','--name',spec['container_name'],'--network','none','--gpus','device='+UUID,'--cpus','8','--memory','32g','--shm-size','8g']
 env=dict(CUDA_VISIBLE_DEVICES=UUID,ADK_MPK_ADMITTED=spec['queue_label'],VLLM_ENABLE_V1_MULTIPROCESSING='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1',TORCHINDUCTOR_COMPILE_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 env['PYTHONPATH']=':'.join(spec['python_paths'])
 for key,value in spec.get('runtime_environment',{}).items():
  if key not in ('LD_PRELOAD','LD_LIBRARY_PATH'):raise ValueError('unexpected runtime environment override')
  env[key]=value
 for key,value in env.items():cmd+=['-e',key+'='+value]
 # Exact absolute paths preserve source/factory hashes and native model path.
 mounts={str(bundle):(str(bundle),True),str(output):(str(output),False)}
 for entry in spec['readonly_mounts']:
  src=Path(entry['source'] if isinstance(entry,dict) else entry).resolve();dst=entry['target'] if isinstance(entry,dict) else str(src);mounts[str(src)]=(dst,True)
 for src,(dst,readonly) in mounts.items():cmd+=['--mount',f'type=bind,source={src},target={dst}'+(',readonly' if readonly else '')]
 cmd+=['--mount',f'type=bind,source={output},target=/out']
 cmd+=['--entrypoint','/usr/bin/timeout',IMAGE,'--signal=TERM','--kill-after=15s',str(spec['timeout_seconds'])+'s','/usr/bin/python3',str(bundle/'controller/screen.py'),'worker','--spec',str(spec_path),'--spec-sha256',spec_sha]
 return cmd


def copy_cache(spec,output):
 manifest=json.loads(Path(spec['cache_manifest_path']).read_text());seed=Path(spec['cache_seed']).resolve()
 import shutil
 for row in manifest['files']:
  relative=Path(row['relative'])
  if relative.is_absolute() or '..' in relative.parts or not relative.parts or relative.parts[0]!='cache':raise ValueError('invalid compiler cache relative path')
  source=seed/relative
  if source.is_symlink() or source.stat().st_size!=row['bytes'] or sha(source)!=row['sha256']:raise ValueError('closed compiler cache bytes changed')
  target=output/'generation'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
 write(output/'cache_copy.json',{'validated_files':len(manifest['files']),'private_copy':True,'image_id':IMAGE})


def outer(args):
 spec,data,reference=read_spec(args.spec,args.spec_sha256)
 if os.environ.get('ADK_MPK_ADMITTED')!=spec['queue_label'] or os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=spec['required_outer_uuids'] or UUID not in spec['required_outer_uuids']:
  raise PermissionError('only primary GPU queue may admit this exact bounded screen')
 output=Path(spec['output_dir']);output.mkdir(parents=True,exist_ok=False);copy_cache(spec,output)
 command=build_command(spec,args.spec,args.spec_sha256);write(output/'launch.json',{'command':command,'spec_sha256':args.spec_sha256,'quality_promotion_allowed':False})
 def stop(signum,frame):raise SystemExit(128+signum)
 old=signal.signal(signal.SIGTERM,stop)
 try:subprocess.run(command,check=True,timeout=spec['timeout_seconds']+30)
 finally:
  subprocess.run(['docker','rm','-f',spec['container_name']],timeout=20,check=False,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  signal.signal(signal.SIGTERM,old)


def serialize(reply):
 row=reply.outputs[0];metrics=reply.metrics
 return {'token_ids':list(row.token_ids),'text':row.text,'finish_reason':row.finish_reason,'stop_reason':row.stop_reason,
   'actual_prompt_token_ids':list(reply.prompt_token_ids),'metrics':None if metrics is None else asdict(metrics)}


def worker(args):
 spec,data,reference=read_spec(args.spec,args.spec_sha256)
 if os.environ.get('ADK_MPK_ADMITTED')!=spec['queue_label'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID or os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING')!='0':raise PermissionError('original physicalGPU1/MP0/primary admission required')
 output=Path('/out/generation');output.mkdir(parents=True,exist_ok=True)
 if any(p.name!='cache' for p in output.iterdir()):raise ValueError('never overwrite previous model records')
 ipc=output/'ipc';ipc.mkdir();os.environ.update(TMPDIR=str(ipc),VLLM_RPC_BASE_PATH=str(ipc),VLLM_WORKER_MULTIPROC_METHOD='spawn',ADK_NATIVE_IDENTITY_DIR=str(output/'identity'))
 for key in ['VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE','CUDA_CACHE_PATH']:
  # Preserve original in-container compiler paths for validated closed cache.
  os.environ[key]='/out/generation/cache/'+key
 from vllm import LLM,SamplingParams
 from runtime_factory import create_factory
 from driver import run as run_candidate
 import torch
 config=copy.deepcopy(data['config']);config['worker_extension_cls']='capture.E2BNumericalCapture'
 write(output/'worker_config.json',{'config':config,'policy':{'temperature':0.,'max_tokens':512,'seed':None,'logprobs':None},'new_extension_only':True})
 llm=LLM(**config);native_target=None;responses=0
 try:
  # Original firstB6 then firstthreeB1 calls preserve target85 warming history.
  # Native case79 variance is retained separately, never erased as a pass.
  with (output/'native_controls.jsonl').open('w') as f:
   for call,group in enumerate([data['requests']]+[[r] for r in data['requests'][:3]],1):
    prompts=[{'prompt_token_ids':r['prompt_token_ids']} for r in group]
    write(output/'native_call_inflight.json',{'call':call,'indices':[r['index'] for r in group],'sampling':{'temperature':0.,'max_tokens':512,'seed':None,'logprobs':None}})
    if call==4:llm.collective_rpc('e2b_numerical_arm')
    replies=llm.generate(prompts,SamplingParams(temperature=0.,max_tokens=512,seed=None,logprobs=None),use_tqdm=False)
    if len(replies)!=len(group):raise ValueError('incomplete original native control')
    for request,reply in zip(group,replies,strict=True):
     if len(reply.outputs)!=1:raise ValueError('wrong native output count')
     row=serialize(reply);f.write(json.dumps({'call':call,'dataset':request['dataset'],'index':request['index'],**row})+'\n');f.flush();responses+=1
     if row['actual_prompt_token_ids']!=request['prompt_token_ids'] or row['metrics'] is None or row['metrics']['is_corrupted'] or row['metrics']['num_preemptions'] or not 1<=len(row['token_ids'])<=512:raise ValueError('changed native input/work/corruption/preemptions')
     if call==4:native_target=row
  if responses!=9 or native_target is None:raise ValueError('native control prefix incomplete')
  compare_native_target(native_target,reference)
  write(output/'native_target_gate.json',{'passed':True,'case85_tokens':335,'exact_token_text_finish':True,'historical_stop_reason_recorded':False,'fresh_stop_reason':native_target['stop_reason'],'all_nine_reproduction_claimed':False})
  captured=llm.collective_rpc('e2b_numerical_take')
  if len(captured)!=1 or len(captured[0])!=8:raise ValueError('actual eight-record native numerical capture required')
  from runtime_factory_v1 import make_runtime
  from numerical_screen import run as run_numerical
  numerical_path=spec['numerical_factory_spec_path']
  numerical_bundle=make_runtime(numerical_path,spec['source_sha256'][numerical_path],torch.cuda.current_stream(),data['requests'][2]['prompt_token_ids'],native_target['token_ids'][0])
  try:
   model_config=json.loads((Path(config['model'])/'config.json').read_text())
   numerical_report=run_numerical(captured[0],model_config,numerical_bundle,Path(numerical_bundle.spec['output_dir'])/'screen')
   if not numerical_report['passed']:raise ValueError('numerical gate failed before model candidate')
  finally:
   numerical_bundle.stream.synchronize();numerical_bundle.runtime.finalize()
  identity=llm.collective_rpc('e2b_native_identity')
  if len(identity)!=1 or identity[0]['uuid']!=UUID:raise ValueError('actual native worker UUID mismatch')
  metrics=native_target['metrics']
  if metrics['num_generation_tokens']!=335 or metrics['last_token_ts']<=metrics['first_token_ts']:raise ValueError('fresh target decode metric coverage required')
  native_seconds_per_token=(metrics['last_token_ts']-metrics['first_token_ts'])/334
  write(output/'fresh_native_decode_baseline.json',{'seconds_per_token':native_seconds_per_token,'decode_intervals':334,'scope':'current native335-token target; no candidate gain claim'})
  actual_factory=create_factory(Path(config['model'])/'config.json',spec['factory_spec_path'],spec['source_sha256'][spec['factory_spec_path']],512,torch.cuda.current_stream())
  def checked_factory(raw,actual_identity,first_token):
   if first_token!=native_target['token_ids'][0]:raise ValueError('native cap1 first token differs; stop before MPK compile')
   step=actual_factory(raw,actual_identity,first_token)
   return PrefixCheckedStep(step,native_target['token_ids'],output,native_seconds_per_token)
  request=next(r for r in data['requests'] if r['index']==85)
  result=run_candidate(llm,request,spec['raw_state_path'],Path(config['model'])/'generation_config.json',512,checked_factory,output/'candidate')
  if result['token_ids']!=reference['token_ids'] or result['finish_reason']!=reference['finish_reason'] or result['stop_reason']!=native_target['stop_reason']:
   raise ValueError('candidate natural stopping/output differs')
  write(output/'completion.json',{'completed':True,'qualified':False,'native_case85_reproduced':True,'candidate_tokens_exact':True,'candidate_tokens':len(result['token_ids']),'functional_full_corpus':False,'native_BF16_bit_gate':'see numerical screen per-operation records; not full-model bit evidence','FP64_gate':'numerical screen unchanged .01/.1; not full-model quality evidence','logprob_gate':'referencecontrolrequestedNone; unavailable','trace':'first actual full-model step only; independently audit retained trace','scope':'native prefill plus persistent model steps plus host greedy sampling/token loop; not complete persistent autoregressive decoding'})
 except BaseException as error:
  write(output/'failure.json',{'error_type':type(error).__name__,'error':str(error),'native_responses':responses,'qualified':False});raise
 finally:
  # Native owns originalweights; do not mutate/copy/drop tensors before MPK close.
  try:llm.collective_rpc('e2b_export_take')
  except Exception:pass


def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('outer','worker'));p.add_argument('--spec',type=Path,required=True);p.add_argument('--spec-sha256',required=True);a=p.parse_args();{'outer':outer,'worker':worker}[a.mode](a)
if __name__=='__main__':main()
