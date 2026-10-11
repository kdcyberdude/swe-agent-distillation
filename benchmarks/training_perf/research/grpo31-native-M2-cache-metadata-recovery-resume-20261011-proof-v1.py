"""Focused source-only shared-KV regression; no framework/actor actions."""
import ast,copy,hashlib,json,os,resource,time
from pathlib import Path
from types import ModuleType,SimpleNamespace as NS
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf/research'
P='grpo31-native-M2-cache-metadata-recovery-resume-20261011-';OLD='grpo31-native-M2-warmup-recovery-resume-20261011-'
G=[];N=[];PINS={};READ=0
def raw(path):
    global READ
    path=Path(path);s=path.stat();assert path==path.resolve() and not path.is_symlink() and 0<s.st_size<=2**21
    b=path.read_bytes();t=path.stat();assert (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)==(t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns,t.st_ctime_ns)
    PINS[str(path)]=dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest());return b
def load(path):
    m=ModuleType('_cache_source');m.__file__=str(path);exec(compile(raw(path),str(path),'exec'),vars(m));return m
def gate(name,value):assert value,name;G.append(name)
def reject(name,fn):
    try:fn()
    except (ValueError,AssertionError):N.append(name);return
    raise AssertionError(name)
def runner(size=4831838208,count=6):
    spec=NS(block_size=16,page_size_bytes=8192,has_layer_views=False)
    groups=[NS(layer_names=['layer'+str(i)],kv_cache_spec=spec) for i in range(count)]
    tensors=[NS(size=size,layers=['layer'+str(i)],layer_stride=8192,block_stride=49152,offset=i*8192,host_resident=False) for i in range(count)]
    return NS(vllm_config=NS(scheduler_config=NS(max_num_seqs=2,max_num_batched_tokens=1024,async_scheduling=False),model_config=NS(max_model_len=32768),cache_config=NS(kv_cache_memory_bytes=4831838208)),kv_cache_config=NS(num_blocks=98304,kv_cache_groups=groups,kv_cache_tensors=tensors))
def allocator_control():
    path=R/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/utils.py';b=raw(path).decode()
    fn=next(n for n in ast.parse(b).body if isinstance(n,ast.FunctionDef) and n.name=='allocate_kv_cache')
    calls=[];buf=object();ns=dict(current_platform=NS(is_rocm=lambda:False),torch=NS(zeros=lambda n,**kw:(calls.append((n,kw)) or buf),int8='int8'),UniformTypeKVCacheSpecs=type('Uniform',(),{}))
    exec(compile('from __future__ import annotations\n'+ast.get_source_segment(b,fn),str(path)+':actual_allocator','exec'),ns)
    r=runner();cache=ns['allocate_kv_cache'](r.kv_cache_config,'strict_RAM_cuda_metadata',None)
    gate('actual installed allocator allocates one common backing despite6 descriptors',len(calls)==1 and calls[0][0]==4831838208 and len(cache)==6 and all(v is buf for v in cache.values()))
    wrong=runner();wrong.kv_cache_config.kv_cache_tensors[1].size-=1
    reject('actual allocator rejects mismatching backing sizes',lambda:ns['allocate_kv_cache'](wrong.kv_cache_config,'strict_RAM_cuda_metadata',None))
def check():
    started=time.monotonic();m=load(H/(P+'runtime-v1.py'));old=load(H/(OLD+'runtime-v1.py'))
    r=runner();events=[];prior_env=dict(os.environ);os.environ['INVOCATION_ID']='a'*32;os.environ['GRPO31_PRIVATE_ACTOR_STARTUP_MANIFEST']='/RAM/manifest.json'
    original_export=m.cache_export;original_frozen=m.frozen
    def export(path,row):
        b=json.dumps(row,sort_keys=True).encode();assert len(b)<=65536
        events.append((str(path),json.loads(b)))
    try:
        m.cache_export=export
        reject('retained old callback overcounts6 valid shared descriptors',lambda:old.native_cache_witness(r))
        m.native_cache_witness(r)
        gate('new callback exportscontext before success and retains unchanged cap',len(events)==2 and events[0][1]['first_failed_predicate'] is None and events[1][1]['shared_backing_allocation_bytes']==4831838208 and events[1][1]['descriptor_size_sum_bytes']==6*4831838208)
        m.native_cache_witness(r);gate('successful callback is exactly once',len(events)==2)
        tests=[('zero blocks',lambda x:setattr(x.kv_cache_config,'num_blocks',0)),('bool blocks',lambda x:setattr(x.kv_cache_config,'num_blocks',True)),('empty groups',lambda x:setattr(x.kv_cache_config,'kv_cache_groups',[])),('empty descriptors',lambda x:setattr(x.kv_cache_config,'kv_cache_tensors',[])),('zero size',lambda x:setattr(x.kv_cache_config.kv_cache_tensors[0],'size',0)),('bool size',lambda x:setattr(x.kv_cache_config.kv_cache_tensors[0],'size',True)),('different backing sizes',lambda x:setattr(x.kv_cache_config.kv_cache_tensors[0],'size',1)),('over unchanged pool',lambda x:[setattr(t,'size',4831838209) for t in x.kv_cache_config.kv_cache_tensors]),('wrong maxseq',lambda x:setattr(x.vllm_config.scheduler_config,'max_num_seqs',3)),('wrong token cap',lambda x:setattr(x.vllm_config.scheduler_config,'max_num_batched_tokens',2048)),('async changed',lambda x:setattr(x.vllm_config.scheduler_config,'async_scheduling',True)),('wrong context',lambda x:setattr(x.vllm_config.model_config,'max_model_len',16384)),('pool changed',lambda x:setattr(x.vllm_config.cache_config,'kv_cache_memory_bytes',4831838209))]
        for name,mutate in tests:
            x=runner();mutate(x);events.clear();reject(name,lambda:m.native_cache_witness(x));assert len(events)==1 and events[0][1]['first_failed_predicate'] and not getattr(x,'_native_M2_cache_exported',False)
        gate('all bad scalar predicates exported beforefail with no success',True)
        events.clear();m.cache_export=lambda *args:(_ for _ in ()).throw(ValueError('create-only context rejected'))
        reject('context write failure prevents success',lambda:m.native_cache_witness(runner()))
        m.cache_export=export
        # Exact complete downstream source inverse plus its changed expression.
        gate('complete postcheck inverse has one declared accounting seam',m._post_after.replace(m._after,m._before)==m._post_before)
        code=compile(m._after,'actual_downstream_KV_predicate','eval');row=m.cache_metadata(runner());row['allocated_KV_tensor_bytes']=row['descriptor_sizes']
        assert eval(code,dict(cache=row,_cache_sources=m._cache_sources))
        for name,mutate in [('postcheck wrong backing',lambda x:x.update(shared_backing_allocation_bytes=1)),('postcheck wrong source',lambda x:x.update(installed_allocator_source_sha256={})),('postcheck failed predicate',lambda x:x['predicates'].update(num_blocks_builtin_positive_int=False))]:
            x=copy.deepcopy(row);mutate(x);reject(name,lambda:(_ for _ in ()).throw(ValueError(name)) if not eval(code,dict(cache=x,_cache_sources=m._cache_sources)) else None)
        gate('actual downstream new predicate mirrors unchanged allocator cap',True)
        for name,sha in m._cache_sources.items():assert hashlib.sha256(raw(R/name)).hexdigest()==sha
        allocator_control()
        tap=raw(m.TAP);assert m.sampler_source(tap)==old.sampler_source(tap)
        c=m.warmup_candidate();wc=raw(c.WARMUP);assert c.warmup_source(wc)==old.warmup_candidate().warmup_source(wc)
        gate('sampler and warmup generated bodies byteidentical',True)
        retained=json.loads(raw(H/(OLD+'proof-v1.json')));gate('retained exact warmup/import/math controls reused',retained['passed'] is True)
        # Actual install's callback global resolves to new exact producer (not the old closure).
        assert m._original_install.__globals__ is vars(m) and m._original_install.__globals__['native_cache_witness'] is m.native_cache_witness
        gate('actual installer namespace binds new callback before native tap',True)
        for name in ('assembly-v1.py','parent-v1.py','worker-v1.py','site-v1.py','wrapper-v1.py'):
            before=raw(H/(OLD+name)).decode();after=raw(H/(P+name)).decode()
            if name in ('worker-v1.py','site-v1.py'):after=after.replace(PINS[str(H/(P+'assembly-v1.py'))]['sha256'],PINS[str(H/(OLD+'assembly-v1.py'))]['sha256'])
            if name=='wrapper-v1.py':after=after.replace(PINS[str(H/(P+'parent-v1.py'))]['sha256'],PINS[str(H/(OLD+'parent-v1.py'))]['sha256'])
            assert after.replace(P,OLD)==before
        gate('all owned lifecycle aliases wholeinverse identities only',True)
    finally:m.cache_export=original_export;m.frozen=original_frozen;os.environ.clear();os.environ.update(prior_env)
    return dict(schema='grpo31_native_M2_shared_KV_metadata_source_proof_v1',passed=True,source_review_passed=True,blockers=[],gates=G,negatives=N,source_pins=PINS,retained_actual_failure=dict(unit_log=dict(bytes=38318,sha256='efc61da3e454b365b2a9e2502e2d3680bbe449c33cf4696d089e8a564d8bf65e'),parent_failure=dict(bytes=4350,sha256='1cbf0b83fcf58f11f413e3d14b43cc79bc7d277b6c2373a54f1982ea0060e507'),cleanup=dict(bytes=4050,sha256='14787281fde7acd52805c8f251fe54095f3f20e0e60c6043160a40cac98d42d2'),scalar_values_not_exported=True,alias_overcount_source_explained=True),scope='Exact installed allocator and scalar/config-only callback; actual cache fit/request progress/RNG/quality unearned',resource=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',source_bytes=READ,wall_seconds=time.monotonic()-started,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,framework_imports=0,GPU_calls=0,tensor_model_DSO_archive_bytes=0))
def bounded_check():
    original=Path.read_bytes
    def bounded(path):
        global READ
        path=Path(path);s=path.stat();assert path==path.resolve() and path.is_relative_to(R) and not path.is_symlink() and path.suffix in ('.py','.json','.md') and 0<s.st_size<=2**21
        b=original(path);t=path.stat();assert (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)==(t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns,t.st_ctime_ns)
        READ+=len(b);assert READ<=64*2**20;PINS[str(path)]=dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest());return b
    Path.read_bytes=bounded
    try:return check()
    finally:Path.read_bytes=original
if __name__=='__main__':
    import sys
    q=H/(P+'proof-v1.json')
    def audit(event,args):
        if event=='open' and (isinstance(args[1],str) and any(c in args[1] for c in 'wax+') or isinstance(args[2],int) and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
            assert isinstance(args[0],(str,os.PathLike)) and Path(args[0])==q,'No actual/reserved output writes'
    sys.addaudithook(audit)
    out=bounded_check();q.open('x').write(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(dict(passed=True,gates=len(G),negatives=len(N),resource=out['resource'])))
