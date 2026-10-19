"""Primary-admitted native335→single-launch resident development screen.

No library/device imports at module import. External nsys uses cudaProfilerApi
capture; its installation/support is a separate primary CPU-image prerequisite.
"""
import argparse,hashlib,importlib.util,json,os,time,uuid
from dataclasses import asdict
from pathlib import Path
from resident_factory import validate_spec,make_runtime
QUARANTINE=[]

def write(path,row):Path(path).write_text(json.dumps(row,indent=2)+'\n')
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def serialize(reply):
    row=reply.outputs[0]
    return {'token_ids':list(row.token_ids),'text':row.text,'finish_reason':row.finish_reason,'stop_reason':row.stop_reason,'actual_prompt_token_ids':list(reply.prompt_token_ids),'metrics':None if reply.metrics is None else asdict(reply.metrics)}

class CapturedRuntime:
    def __init__(self,runtime,stream,output):self.runtime=runtime;self.stream=stream;self.output=Path(output);self.launches=0
    def __getattr__(self,name):return getattr(self.runtime,name)
    def __call__(self,default_stream):
        if default_stream is not self.stream or self.launches:raise ValueError('one exact resident stream/host launch required')
        if os.environ.get('ADK_NSYS_CAPTURE_ADMITTED')!='1':raise PermissionError('external Nsight capture must be explicitly admitted')
        import torch
        self.launches+=1;started=time.monotonic_ns();torch.cuda.profiler.start()
        try:
            self.runtime(default_stream=default_stream)
            default_stream.synchronize()
        finally:
            torch.cuda.profiler.stop()
            write(self.output/'capture_host_interval.json',{'host_launches':self.launches,'started_monotonic_ns':started,'completed_monotonic_ns':time.monotonic_ns(),'scope':'actual resident runtime call through stream completion; external trace still requires closed audit'})

def run(spec_path,spec_sha):
    spec=validate_spec(spec_path,spec_sha) # all predecessor/source/admission checks before imports
    output_root=Path(spec['output_dir'])
    output=output_root/'worker';output.mkdir(parents=True,exist_ok=False)
    data=json.loads(Path(spec['input_path']).read_text());reference=json.loads(Path(spec['reference_path']).read_text())
    gates=load('original_native_gates',spec['frozen_gates_path']);gates.validate_public_input(data)
    from vllm import LLM,SamplingParams
    import torch
    from bridge import E2BBridge,normalize_native_export
    from cache_binding import stop_policy
    from model_decode import decode
    config=dict(data['config']);config['worker_extension_cls']='capture.E2BNumericalCapture'
    model_config=json.loads((Path(config['model'])/'config.json').read_text())
    import shutil
    cache=json.loads(Path(spec['cache_manifest_path']).read_text())
    if cache['image_id']!=spec['image_id'] or len(cache['files'])!=1174:raise ValueError('original validated compiler cache required')
    for row in cache['files']:
        relative=Path(row['relative'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0]!='cache':raise ValueError('invalid cache path')
        source=Path(spec['cache_seed'])/relative
        if source.is_symlink() or source.stat().st_size!=row['bytes'] or hashlib.sha256(source.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('original cache changed')
        target_cache=output_root/'generation'/relative;target_cache.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target_cache)
    ipc=output/'ipc';ipc.mkdir();os.environ.update(TMPDIR=str(ipc),VLLM_RPC_BASE_PATH=str(ipc),VLLM_WORKER_MULTIPROC_METHOD='spawn',ADK_NATIVE_IDENTITY_DIR=str(output/'identity'))
    for key in ('VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE','CUDA_CACHE_PATH'):os.environ[key]='/out/generation/cache/'+key
    llm=LLM(**config);bundle=None;bridge=None;responses=0
    try:
        target=None
        with (output/'native_controls.jsonl').open('w') as f:
            for call,group in enumerate([data['requests']]+[[r] for r in data['requests'][:3]],1):
                replies=llm.generate([{'prompt_token_ids':r['prompt_token_ids']} for r in group],SamplingParams(temperature=0.,max_tokens=512,seed=None,logprobs=None),use_tqdm=False)
                if len(replies)!=len(group):raise ValueError('partial native control')
                for request,reply in zip(group,replies,strict=True):
                    if len(reply.outputs)!=1:raise ValueError('wrong native output count')
                    row=serialize(reply);f.write(json.dumps({'call':call,'index':request['index'],'dataset':request['dataset'],**row})+'\n');f.flush();responses+=1
                    if row['actual_prompt_token_ids']!=request['prompt_token_ids'] or row['metrics'] is None or row['metrics']['is_corrupted'] or row['metrics']['num_preemptions']:raise ValueError('native work/corruption changed')
                    if call==4:target=row
        if responses!=9 or target is None:raise ValueError('original native warming history incomplete')
        gates.compare_native_target(target,reference)
        if len(target['token_ids'])!=335:raise ValueError('original native335 target required')
        write(output/'fresh_native_gate.json',{'passed':True,'tokens':335,'all_nine_exact_reproduction_claimed':False})
        request=next(r for r in data['requests'] if r['index']==85);prompt=request['prompt_token_ids']
        generation=json.loads((Path(config['model'])/'generation_config.json').read_text());policy=stop_policy(generation,512,len(prompt))
        processor=llm.llm_engine.input_processor;effective=SamplingParams(temperature=0.,max_tokens=512,seed=None,logprobs=None)
        effective.update_from_generation_config(processor.generation_config_fields,processor.renderer.get_eos_token_id())
        if effective.all_stop_token_ids!=policy['eos_ids'] or effective.eos_token_id!=policy['primary_eos_id'] or effective.ignore_eos:raise ValueError('effective original EOS policy changed')
        arm=llm.collective_rpc('e2b_export_arm',args=(prompt,spec['raw_state_path']))
        if len(arm)!=1 or not arm[0]['armed']:raise ValueError('one native same-process export required')
        first=llm.generate([{'prompt_token_ids':prompt}],SamplingParams(temperature=0.,max_tokens=1,seed=None,logprobs=None),use_tqdm=False)
        if len(first)!=1 or list(first[0].prompt_token_ids)!=prompt or len(first[0].outputs)!=1 or len(first[0].outputs[0].token_ids)!=1 or first[0].metrics is None or first[0].metrics.is_corrupted or first[0].metrics.num_preemptions:raise ValueError('native prefill boundary invalid')
        token=int(first[0].outputs[0].token_ids[0])
        if token!=target['token_ids'][0]:raise ValueError('native cap1 first token differs')
        exports=llm.collective_rpc('e2b_export_take')
        if len(exports)!=1:raise ValueError('single original native export required')
        stream=torch.cuda.current_stream();bundle=make_runtime(spec_path,spec_sha,stream,prompt,token)
        bridge=E2BBridge(normalize_native_export(exports[0],arm[0]['identity'],token,1),model_config['text_config']['layer_types'],spec['GPU_uuid'],uuid.uuid4().hex,min(512,32768-len(prompt)),(1,106,50))
        runtime=CapturedRuntime(bundle.runtime,stream,output)
        result,controls=decode(runtime,bridge,bridge.epoch,bundle.token,bundle.position,bundle.outputs['logits_softcap'],model_config,token,len(prompt),512,stream,output/'compiled')
        write(output/'resident_result.json',result)
        if result['token_ids']!=target['token_ids'] or result['finish_reason']!=target['finish_reason'] or result['stop_reason']!=target['stop_reason']:raise ValueError('resident335 natural tokens/stopping differs')
        metrics=target['metrics']
        native_seconds=metrics['last_token_ts']-metrics['first_token_ts']
        end_trace=result['device_END_trace'];resident_seconds=(end_trace[-1][0]-end_trace[0][0])*1e-9
        if native_seconds<=0 or resident_seconds<=0:raise ValueError('matched334 decode timing incomplete')
        speed={'matched_decode_intervals':334,'native_seconds':native_seconds,'resident_device_END_seconds':resident_seconds,'slowdown_heuristic':resident_seconds/native_seconds,'max_slowdown':4.0,'passed':resident_seconds/native_seconds<=4.0,'scope':'short exact-output development rejection screen; Nsight overhead present, no final speedup claim'}
        write(output/'short_speed_screen.json',speed)
        if not speed['passed']:raise ValueError('resident candidate clearly slower than fresh native; no promotion')
        write(output/'completion.json',{'completed':True,'tokens_exact':335,'host_model_launches':runtime.launches,'geometry':{'W':96,'S':4,'remote':0,'CUTLASS':True},'qualified':False,'scope':'native prefill + resident B1 greedy model decode; external closed trace audit/full quality/600s comparison pending'})
    except BaseException as error:
        write(output/'failure.json',{'error_type':type(error).__name__,'error':str(error),'native_responses':responses,'qualified':False});raise
    finally:
        if bundle is not None:
            try:bundle.stream.synchronize();bundle.runtime.finalize()
            except BaseException as error:
                QUARANTINE.append((bundle,bridge,error));raise
        try:llm.collective_rpc('e2b_export_take')
        except Exception:pass

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--spec-sha256',required=True);a=p.parse_args();run(a.spec,a.spec_sha256)
