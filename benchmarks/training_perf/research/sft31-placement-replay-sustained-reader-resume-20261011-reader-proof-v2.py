"""Physical main through the real cost/identity gate; stop before any source phase."""
import ast,builtins,copy,contextlib,hashlib,importlib.machinery,io,json,os,resource,signal,sys,time,types
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='sft31-placement-replay-sustained-reader-resume-20261011-'
OUT=H/(P+'reader-proof-v2.json')
REAL_BYTES,REAL_TEXT,REAL_OPEN,REAL_EXISTS=Path.read_bytes,Path.read_text,Path.open,Path.exists
REAL_STAT=Path.stat
REAL_EXEC,REAL_IMPORT=builtins.exec,builtins.__import__
CACHE={};READS=0;RAM={};WRITES={};EVENTS=[];ACTIVE=0
def require(ok,message):
    if not ok:raise AssertionError(message)
def source(path):
    global READS
    path=Path(path).absolute();key=str(path)
    if key in RAM:return RAM[key]
    if not path.is_relative_to(ROOT):return REAL_BYTES(path)
    require(path.is_relative_to(H) and path.suffix in ('.py','.json'),'No job/archive/model/trace/state reads')
    require(path.stat().st_size<=2<<20,'Single source/metadata2MiB')
    if key not in CACHE:
        with REAL_OPEN(path,'rb') as stream:CACHE[key]=stream.read()
        READS+=len(CACHE[key]);require(READS<=32<<20,'Source/metadata32MiB')
    return CACHE[key]
def pin(path):
    raw=source(path);return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def probe_open(path,mode='r',*args,**kwargs):
    path=Path(path).absolute()
    if any(c in mode for c in 'wxa+'):
        require(path.name in (P+'failure-v1.json',P+'failure-v2.json'),'Only RAM failure write')
        class Retained(io.BytesIO):
            def close(self):WRITES[str(path)]=self.getvalue();super().close()
        return Retained()
    if str(path) in RAM:
        return io.BytesIO(RAM[str(path)]) if 'b' in mode else io.StringIO(RAM[str(path)].decode())
    if path.is_relative_to(ROOT):return io.BytesIO(source(path)) if 'b' in mode else io.StringIO(source(path).decode())
    return REAL_OPEN(path,mode,*args,**kwargs)
class BeforeSource(BaseException):pass
def stop(*args,**kwargs):
    frame=sys._getframe(1)
    while frame and not (frame.f_code.co_name=='main' and frame.f_code.co_filename.endswith(':whole_closed_combined_actualN_inverse')):frame=frame.f_back
    require(frame is not None,'Actual composed main reached sentinel')
    review=frame.f_locals['review'];namespace=frame.f_globals
    require(review['cost']==namespace['COST'] and review['reader']['path']==str(Path(namespace['__file__']).resolve()),'Actual main cost/physical identity witnessed')
    EVENTS.append(dict(actual_main_file=namespace['__file__'],actual_main_cost=copy.deepcopy(namespace['COST'])))
    EVENTS.append('cost_and_reader_identity_passed_before_source');raise BeforeSource('Stop before first source/archive/runtime/finite phase')
def execution(code,namespace=None,locals=None):
    if namespace is None:
        import inspect
        frame=inspect.currentframe().f_back;namespace=frame.f_globals;locals=frame.f_locals
    REAL_EXEC(code,namespace,locals)
    if isinstance(code,types.CodeType) and code.co_filename.endswith(':whole_closed_combined_actualN_inverse'):
        namespace['close']=stop
        EVENTS.append(dict(inherited_file_before_successor_binding=namespace['__file__'],cost=copy.deepcopy(namespace['COST'])))
def imported(name,*args,**kwargs):
    require(name.split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','vllm'),'No framework import')
    module=REAL_IMPORT(name,*args,**kwargs)
    if name=='os':
        view=types.ModuleType('os');view.__dict__.update(vars(module));view.sched_getaffinity=lambda _: {46};return view
    if name=='resource':
        view=types.ModuleType('resource');view.__dict__.update(vars(module))
        view.setrlimit=lambda key,value:require(key==resource.RLIMIT_AS and value==(4*2**30,)*2,'Exact unchanged declared reader RAM')
        return view
    if name=='signal':
        view=types.ModuleType('signal');view.__dict__.update(vars(module));view.signal=lambda *_:None;view.alarm=lambda _:0;return view
    return module
def exists(path):
    if Path(path).name==P+'failure-v1.json' and ACTIVE==1:return False  # Represent the historical first entry, not a real retry.
    return REAL_EXISTS(path)
def stat(path,*args,**kwargs):
    if str(path) in RAM:return os.stat_result((0o100444,987654,123,1,0,0,len(RAM[str(path)]),1,1,1))
    return REAL_STAT(path,*args,**kwargs)
def physical(version,review):
    global ACTIVE
    ACTIVE=version;EVENTS.clear();WRITES.clear()
    path=H/(P+f'reader-v{version}.py');permit=H/(P+f'root-review-v{version}.json')
    RAM[str(permit)]=(json.dumps(review,sort_keys=True,indent=2)+'\n').encode()
    sys.argv=[str(path),'--run','--root-runtime-review',str(permit)]
    try:
        with contextlib.redirect_stdout(io.StringIO()):REAL_EXEC(compile(source(path),str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
    except BeforeSource:return 'sentinel'
    except (ValueError,KeyError,AssertionError) as error:return str(error)
    raise AssertionError('Physical main did not stop')
def main():
    started=time.monotonic();prior_argv=sys.argv[:];oldcode=importlib.machinery.SourceFileLoader.get_code
    permit=H/(P+'root-review-v1.json');failure=H/(P+'failure-v1.json')
    review=json.loads(source(permit));failure_value=json.loads(source(failure));cost=H/'sft31-sustained-root-readout-prep-resume-20261011-root-cost-v1.json'
    cost_value=json.loads(source(cost));require(review['cost']==cost_value['cost'],'Exact actually issued cost/permit dictionaries')
    packet_pins={name:pin(H/(P+name)) for name in ('reader-v1.py','reader-v2.py','root-review-v1.json','failure-v1.json')}
    require(failure_value['exception']=='Exact root current-reader/source/runtime/finite cost admission' and failure_value['retained_finite_gate'] is None,'Retained real V1 identity failure')
    try:
        Path.read_bytes=source;Path.read_text=lambda p,*a,**kw:source(p).decode();Path.open=probe_open;Path.exists=exists;Path.stat=stat
        builtins.exec=execution;builtins.__import__=imported
        importlib.machinery.SourceFileLoader.get_code=lambda loader,name:compile(source(Path(loader.path)),loader.path,'exec')
        require(physical(1,review)=='Exact root current-reader/source/runtime/finite cost admission','Actual V1 physical cost/identity failure reproduced')
        require('cost_and_reader_identity_passed_before_source' not in EVENTS,'V1 never reached first source phase')
        module=types.ModuleType('recovery_source');module.__file__=str(H/(P+'reader-v2.py'))
        REAL_EXEC(compile(source(Path(module.__file__)),module.__file__,'exec'),vars(module))
        new=copy.deepcopy(review);new['reader']=packet_pins['reader-v2.py'];new['pre_source_entry_recovery']=module.ENTRY_RECOVERY
        require(physical(2,new)=='sentinel','Actual V2 physical main passes exact real-dictionary cost/identity gate')
        require(EVENTS.count('cost_and_reader_identity_passed_before_source')==1,'One source-phase sentinel; zero actual phases')
        positives=copy.deepcopy(EVENTS);negatives=[]
        for name,mutate in (
            ('missing_exact_recovery',lambda d:d.pop('pre_source_entry_recovery')),
            ('different_failure_pin',lambda d:d['pre_source_entry_recovery']['failure'].__setitem__('sha256','0'*64)),
            ('wrong_reader_identity',lambda d:d['reader'].__setitem__('path',str(H/(P+'reader-v1.py')))),
            ('wrong_cost',lambda d:d['cost'].__setitem__('source_meta_bytes',1)),
            ('changed_original_AP',lambda d:d['GPU_AP'].__setitem__('sha256','0'*64))):
            bad=copy.deepcopy(new);mutate(bad);result=physical(2,bad)
            require(result!='sentinel' and 'cost_and_reader_identity_passed_before_source' not in EVENTS,'Strict physical negative '+name);negatives.append(dict(name=name,error=result))
        # Existence of any old phase output prevents retry, including a tiny finite gate.
        old_exists=REAL_EXISTS
        for suffix in ('source-closure','runtime-closure','finite-gate','finite-closure'):
            target=H/(P+suffix+'-v1.json')
            Path.exists=lambda p,target=target:True if Path(p)==target else exists(p)
            result=physical(2,new);require(result!='sentinel','Prior phase prevents recovery');negatives.append(dict(name='prior_'+suffix,error=result))
        for suffix in ('source-closure','runtime-closure','finite-gate','finite-closure','failure'):
            target=H/(P+suffix+'-v2.json')
            RAM[str(target)]=b'{}'
            Path.exists=lambda p,target=target:True if Path(p)==target else exists(p)
            result=physical(2,new);require(result!='sentinel','Retained V2 phase/failure prevents repeat');negatives.append(dict(name='new_'+suffix,error=result))
            RAM.pop(str(target))
        Path.exists=exists
        require(module.COST==review['cost'],'No COST change')
        require(not any(name in sys.modules for name in ('torch','triton','numpy','transformers','safetensors','vllm')),'Framework-free source proof')
    finally:
        Path.read_bytes,Path.read_text,Path.open,Path.exists=REAL_BYTES,REAL_TEXT,REAL_OPEN,REAL_EXISTS
        Path.stat=REAL_STAT
        builtins.exec,builtins.__import__=REAL_EXEC,REAL_IMPORT;importlib.machinery.SourceFileLoader.get_code=oldcode;sys.argv=prior_argv
    result=dict(schema='sustained_actualN_physical_reader_identity_recovery_source_proof_v2',passed=True,packet=packet_pins,actual_issued_cost=pin(cost),
        real_V1_permit_and_failure_used=True,V1_cost_equals_dynamic_COST=True,V1_inherited_file_identity_mismatch_reproduced=True,
        V2_physical_main_through_cost_identity_before_source=True,positive=positives,negatives=negatives,
        whole_source_inverse=True,actual_source_runtime_finite_phases=0,GPU_calls=0,framework_imports=0,payload_bytes=0,
        collaborators='Real frozen source composition/bind and exact issued permit/cost/failure dictionaries. CPU46, rlimit and signal descriptors only; proposed V2 permit and failure writes in RAM. Close sentinel before first source/archive open.',
        qualification_promoted=False,source_sha256={path:hashlib.sha256(raw).hexdigest() for path,raw in CACHE.items() if Path(path).suffix=='.py' or 'policy-v1.json' in path},
        source_metadata_bytes=READS,CPU_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    OUT.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n');print(json.dumps(dict(passed=True,negatives=len(negatives),bytes=READS,seconds=result['CPU_seconds'])))
if __name__=='__main__':main()
