"""Private original-M2 runtime plus bounded decode observer; no launch on import."""
import ast, hashlib, math
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-native-M2-cache-metadata-recovery-resume-20261011-runtime-v1.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='a67740d00d985698e0da1bbd5af7b556a106144d5b050ade96c41623bdea9e05':raise ValueError('Frozen shared-KV runtime')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
P='grpo31-vllm-megakernel-resume-20261011-scheduler-'
_prior_install=install_native_helpers
_prior_provenance=helper_provenance
_prior_request_capture=request_and_capture
PROFILE=HERE/(P+'profile-v1.py')
PROFILE_SHA='3b64c25aa7a2a94a36af4489fadf3e4ff9ebe474a04fe801c8f03eb61e2d3821'
STAGED=ADAPTERS/'vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py'
STAGED_SHA='84d58f2755efd8d81a76a3b60482541661a6facb75ce73e278173136e05b41dc'

def profile_method():
    """Keep actual staged CURRENT/native sampler hooks, not just installed source."""
    import copy
    tree=ast.parse(frozen(STAGED,STAGED_SHA));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GPUModelRunner')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='execute_model')
    original=copy.deepcopy(fn)
    start=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.If) and ast.unparse(n.test)=='batch_desc.cg_mode == CUDAGraphMode.FULL' and any('run_fullgraph' in ast.unparse(x) for x in n.body))
    stop=next(i for i,n in enumerate(fn.body) if ast.unparse(n)=='self.kv_connector.finish_forward()')
    require(start<stop,'Actual native model branch through connector finish')
    before=ast.parse('_grpo31_probe = getattr(self, "_grpo31_decode_profile", None)\n_grpo31_ticket = _grpo31_probe.begin(self, scheduler_output, batch_req_state, batch_desc, dummy_run) if _grpo31_probe else None').body
    final=ast.parse('if _grpo31_probe:\n    _grpo31_probe.end(_grpo31_ticket)').body
    wrapped=ast.Try(body=fn.body[start:stop+1],handlers=[],orelse=[],finalbody=final)
    fn.body[start:stop+1]=before+[wrapped]
    inverse=copy.deepcopy(fn);inverse.body[start:start+3]=copy.deepcopy(wrapped.body)
    require(ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False),'Exact staged execute_model inverse including native hooks/decorator')
    return ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))

def attach_profile(runner):
    import types
    require(not hasattr(runner,'_grpo31_decode_profile'),'Single after-load profile binding')
    require(not runner.lora_manager.list_adapters(),'Original BASE zero loaded adapters')
    native=sys.modules['vllm.v1.worker.gpu.model_runner']
    ns=dict(vars(native));exec(compile(profile_method(),str(_physical)+':actual_staged_native_profile','exec'),ns)
    profile=load(PROFILE,PROFILE_SHA)
    observer=profile.DecodeProfile(cuda=native.torch.cuda,policy_epoch='base',enabled=True)
    runner._grpo31_profile_original_method=runner.execute_model
    runner.execute_model=types.MethodType(ns['execute_model'],runner)
    runner._grpo31_decode_profile=observer
    runner._grpo31_profile_finished=set()

def export_profile(runner):
    observer=runner._grpo31_decode_profile
    row=observer.retire()  # Native finish/copy completion already joined the sampled output.
    require(not row['error'] and row['rows'],'Actual bounded profile completed')
    runner.execute_model=runner._grpo31_profile_original_method
    del runner._grpo31_profile_original_method
    del runner._grpo31_decode_profile
    row.update(pid=os.getpid(),invocation_id=os.environ['INVOCATION_ID'],policy_version='base',
        restored_original_bound_method=True,finished_native_request_ids=sorted(runner._grpo31_profile_finished),
        source=profile_provenance())
    path=Path(os.environ['GRPO31_PRIVATE_ACTOR_STARTUP_MANIFEST']).parent/'native-M2'/'decode-profile.json'
    raw=(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n').encode()
    require(len(raw)<=262144,'Profile export256KiB')
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())

def profile_provenance():
    return dict(runtime_sha256=digest(_physical.read_bytes()),observer_sha256=PROFILE_SHA,
        staged_runner_sha256=STAGED_SHA,method_AST_sha256=digest(ast.dump(profile_method(),include_attributes=False).encode()),
        method_inverse_verified=True,after_load_before_requests=True,max_steps=64,max_seconds=30,max_events=128)

def helper_provenance():
    row=_prior_provenance();row['decode_profile']=profile_provenance();return row

def install_native_helpers(assembly):
    _prior_install(assembly)
    tap=sys.modules['vllm30_v2_capture_tap_v2'];resident=sys.modules['vllm30_v2_resident_hook_v5']
    original_register=tap.register;original_finish=resident.after_request_finished
    def register(runner,req):
        result=original_register(runner,req)
        witness=getattr(runner,'_grpo_v2_requests',{}).get(req.req_id)
        if witness is not None:
            require(hasattr(runner,'_grpo31_decode_profile'),'Profile bound after actual load before request')
            runner._grpo31_decode_profile.register(req.req_id,seed=req.sampling_params.seed,
                prompt_ids_sha256=witness['prompt_sha256'],prompt_tokens=witness['prompt_token_count'],
                requested_output=req.sampling_params.max_tokens,policy_epoch='base')
        return result
    def finish(runner,native_request_id):
        result=original_finish(runner,native_request_id)
        observer=getattr(runner,'_grpo31_decode_profile',None)
        if observer is not None and native_request_id in observer.requests:
            runner._grpo31_profile_finished.add(native_request_id)
            if len(runner._grpo31_profile_finished)==2:export_profile(runner)
        return result
    tap.register=register;resident.after_request_finished=finish

def request_and_capture(*args,**kwargs):
    result=_prior_request_capture(*args,**kwargs)
    out=args[6];owner=args[2];witness=args[3]
    path=out/'native-M2'/'decode-profile.json';raw=content_read(path,cap=262144);row=json.loads(raw)
    require(row['pid']==witness['pid'] and row['invocation_id']==owner['invocation_id'] and row['restored_original_bound_method'] is True and row['source']==profile_provenance(),'Exact native profiler owner/source/restore join')
    joined=result['native_metadata_closure']['requests']
    ids={entry['native_token_density_binding']['native_request_id'] for entry in joined}
    require(len(ids)==2 and set(row['registered_requests'])==ids and set(row['finished_native_request_ids'])==ids,'Both original requests registered/finished')
    require(0<len(row['rows'])<=64 and all(r['cuda_ms'] is not None and math.isfinite(r['cuda_ms']) and r['cuda_ms']>=0 and set(r['native_request_ids'])<=ids for r in row['rows']),'Completed bounded native intervals')
    result['decode_profile']=dict(path=str(path),bytes=len(raw),sha256=digest(raw),rows=len(row['rows']),scope=row['metric'])
    return result

if __name__=='__main__':print('DEFAULT_OFF_ACTUAL_NATIVE_M2_PROFILE_RUNTIME')
