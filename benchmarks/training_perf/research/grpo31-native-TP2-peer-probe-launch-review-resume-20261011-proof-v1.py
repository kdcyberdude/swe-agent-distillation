"""Focused UUID repair and physical root-launch chain; all authority/FDs are RAM."""
import ast, copy, fcntl, hashlib, io, json, os, re, resource, sys, time
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from uuid import UUID
from contextlib import redirect_stdout

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-native-TP2-peer-probe-launch-review-resume-20261011-'
OLD='grpo31-native-TP2-peer-probe-prep-resume-20261011-'
LAUNCH=H/'grpo31-native-TP2-peer-probe-root-resume-20261011-launch-v1.py'

def source(path):
    b=path.read_bytes();assert len(b)<=2**20
    return b

def ref(path):
    b=source(path);return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def load(path):
    m=ModuleType('_TP2_source');m.__file__=str(path)
    exec(compile(source(path),str(path),'exec'),vars(m));return m

def rejected(fn):
    try:fn()
    except (ValueError,AssertionError):return
    raise AssertionError('Expected fail-before-exec rejection')

def physical(prep,change=None):
    """Actual launcher main/create/read and actual worker authority; no live I/O."""
    raw=source(LAUNCH);launch=load(LAUNCH);worker_path=H/(P+'worker-v1.py');worker=load(worker_path)
    encoded=lambda value:(json.dumps(value,sort_keys=True)+'\n').encode()
    ram={};events=[];execs=[];exports=[];pid=811;ticks=923;boot='fixture-boot'
    out=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/prep['job_label']/'worker'
    config_path=H/(P+'RAM-config.json');prep_path=H/(P+'preparation-v1.json')
    lib_path=H/(P+'RAM-library.json');review_path=H/(P+'RAM-source-review.json');interpreter_path=H/(P+'RAM-interpreter.json')
    def put(path,value):
        ram[str(path)]=encoded(value)
        return dict(path=str(path),bytes=len(ram[str(path)]),sha256=hashlib.sha256(ram[str(path)]).hexdigest())
    prep_ref=put(prep_path,prep)
    interpreter=put(interpreter_path,dict(path='/home/kd/anaconda3/bin/python3.12',stat=[3,9,13,71]))
    libraries=put(lib_path,dict(passed=True,interpreter_identity=interpreter,libraries=dict(nccl=dict(path='/RAM/native-nccl.so'))))
    review=put(review_path,dict(source_review_passed=True,blockers=[],reviewed_source_sha256={str(worker_path):{k:v for k,v in ref(worker_path).items() if k!='path'}}))
    config=dict(preparation=prep_ref,worker=ref(worker_path),boot_id=boot,graphics_owners=[dict(pid=411,start_ticks=74)],libraries=libraries,source_review=review)
    if change:change(config,ram)
    config_ref=put(config_path,config)
    def proc(start):return '999 (RAM launcher) '+ ' '.join(['S']+['0']*18+[str(start)])
    ram['/proc/sys/kernel/random/boot_id']=(boot+'\n').encode()
    ram['/proc/self/stat']=proc(ticks).encode();ram['/proc/411/stat']=proc(74).encode()
    expected=[ROOT/'grpo_workstation_lab/orchestration/lease.lock']+[
        ROOT/'grpo_workstation_lab/orchestration/gpu-leases'/(x+'.lock') for x in prep['pair_UUIDs']]
    fdpaths={str(i+10):str(path) for i,path in enumerate(expected)}
    if change and getattr(change,'missing_FD',False):fdpaths.pop('12')
    class Stream(io.StringIO):
        def __init__(self,path):super().__init__();self.path=path
        def fileno(self):return 99
        def __exit__(self,*args):
            assert not args[0];ram[self.path]=self.getvalue().encode();exports.append(self.path);self.close()
    class RAMPath:
        def __init__(self,value):self.value=str(value)
        def __str__(self):return self.value
        def __fspath__(self):return self.value
        def __hash__(self):return hash(self.value)
        def __eq__(self,other):return self.value==str(other)
        def __truediv__(self,value):return RAMPath(self.value+'/'+str(value))
        def resolve(self):return self
        def is_absolute(self):return self.value.startswith('/')
        def is_dir(self):return self.value==str(out)
        def stat(self):
            if self.value=='/home/kd/anaconda3/bin/python3.12':return NS(st_dev=3,st_ino=9,st_size=13,st_mtime_ns=71)
            return NS(st_size=len(ram[self.value]))
        def read_bytes(self):return ram[self.value]
        def read_text(self):return self.read_bytes().decode()
        def open(self,mode):
            assert mode=='x' and self.value.startswith(str(out)+'/') and self.value not in ram
            return Stream(self.value)
        def chmod(self,mode):assert mode==0o444
    fake=NS(**vars(os));fake.environ=dict(CUDA_VISIBLE_DEVICES=','.join(prep['pair_UUIDs']))
    fake.sched_getaffinity=lambda pid:{0,1,2,3};fake.listdir=lambda path:list(fdpaths)
    fake.readlink=lambda path:fdpaths[path.rsplit('/',1)[1]]
    fake.set_inheritable=lambda fd,value:events.append(('inherit',fd,value))
    fake.fsync=lambda fd:None;fake.getpid=lambda:pid
    class Stop(BaseException):pass
    def execv(path,command):execs.append((path,command));raise Stop()
    fake.execv=execv
    launch.Path=RAMPath;launch.ROOT=RAMPath(ROOT);launch.H=RAMPath(H);launch.os=fake
    launch.fcntl=NS(LOCK_SH=fcntl.LOCK_SH,LOCK_EX=fcntl.LOCK_EX,LOCK_NB=fcntl.LOCK_NB,
        flock=lambda fd,mode:events.append(('flock',fd,mode)))
    launch.time=NS(time=lambda:100.);launch.uuid=NS(uuid4=lambda:NS(hex='a'*32))
    prior=list(sys.argv)
    try:
        sys.argv=[str(LAUNCH),'--run','--config',str(config_path),'--config-sha256',config_ref['sha256'],'--output',str(out)]
        if change and getattr(change,'wrong_SHA',False):sys.argv[5]='f'*64
        try:launch.main()
        except Stop:pass
        if change:
            assert not execs and not exports;return
        assert len(execs)==1 and len(exports)==4
        assert events==[('flock',10,fcntl.LOCK_SH|fcntl.LOCK_NB),('inherit',10,True),
            ('flock',11,fcntl.LOCK_EX|fcntl.LOCK_NB),('inherit',11,True),
            ('flock',12,fcntl.LOCK_EX|fcntl.LOCK_NB),('inherit',12,True)]
        permit=json.loads(ram[str(out/'root-permit.json')]);command=execs[0][1]
        assert command[:6]==prep['future_command'][:6] and command[6]==str(worker_path)
        assert command[9]==str(out/'root-permit.json') and command[11]==str(len(ram[command[9]]))
        assert command[13]==hashlib.sha256(ram[command[9]]).hexdigest()
        assert permit['torchrun_parent_pid']==pid and permit['torchrun_parent_start_ticks']==ticks
        assert permit['issued_unix']==100 and permit['expires_unix']==160
        worker.pin=lambda path:({k:v for k,v in prep_ref.items() if k!='path'} if str(path)==str(prep_path)
            else {k:v for k,v in ref(worker_path).items() if k!='path'})
        assert worker.authority(permit,prep,101,boot,0,pid,ticks) is permit
        bad=copy.deepcopy(permit);bad['worker']=ref(H/(OLD+'worker-v1.py'))
        rejected(lambda:worker.authority(bad,prep,101,boot,0,pid,ticks))
        return dict(actual_main_read_create_and_exec_chain=True,issued_RAM_evidence=4,
            inherited_lab_SH_pair_EX_preserved=True,PID_start_ticks_preserved_through_exec=True,
            worker_authority_passed=True,old_worker_authority_rejected=True)
    finally:sys.argv=prior

def main():
    started=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
    worker=load(H/(P+'worker-v1.py'));old=source(H/(OLD+'worker-v1.py')).decode();new=source(H/(P+'worker-v1.py')).decode()
    provider=source(H/'e2b-grpo-B1-base-gemv-fusion-next-resume-20261011-worker-v2.py').decode()
    helper=ast.get_source_segment(provider,next(n for n in ast.parse(provider).body if isinstance(n,ast.FunctionDef) and n.name=='canonical_device_uuid'))+'\n\n'
    assert ast.dump(next(n for n in ast.parse(new).body if isinstance(n,ast.FunctionDef) and n.name=='canonical_device_uuid'),include_attributes=False)==ast.dump(ast.parse(helper).body[0],include_attributes=False)
    changes=[('import argparse, ctypes, hashlib, json, os, stat, sys, time','import argparse, ctypes, hashlib, json, os, re, stat, sys, time'),
        ('from pathlib import Path','from pathlib import Path\nfrom uuid import UUID'),(OLD,P),('def preflight(args):',helper+'def preflight(args):'),
        ("    require(props.uuid==PAIR[rank] and (props.major,props.minor)==(12,0),'Fresh rank/card UUID')",
         "    actual_uuid=props.uuid\n    normalized_uuid=canonical_device_uuid(actual_uuid,torch._C._CUuuid)\n    device_uuid=dict(raw_type=type(actual_uuid).__module__+'.'+type(actual_uuid).__qualname__,\n        raw_text=str(actual_uuid),normalized=normalized_uuid,\n        raw_bytes=list(actual_uuid.bytes) if type(actual_uuid) is torch._C._CUuuid else None)\n    require(normalized_uuid==PAIR[rank] and (props.major,props.minor)==(12,0),'Fresh rank/card UUID')"),
        ("'UUID':props.uuid,'card':props.name","'UUID':normalized_uuid,'actual_device_uuid':device_uuid,'card':props.name")]
    inverse=new
    for before,after in reversed(changes):assert inverse.count(after)==1;inverse=inverse.replace(after,before)
    assert inverse==old
    bare=worker.PAIR[0][4:];data=list(UUID(bare).bytes)
    class NativeUUID:
        def __init__(self,text=bare,values=data):self.text=text;self.bytes=values
        def __str__(self):return self.text
    uuidfn=worker.canonical_device_uuid
    assert uuidfn(NativeUUID(),NativeUUID)==worker.PAIR[0] and uuidfn(worker.PAIR[1],NativeUUID)==worker.PAIR[1]
    assert NativeUUID()!=worker.PAIR[0]
    for value in (NativeUUID(values=data[:-1]),NativeUUID(text=bare.upper()),NativeUUID(values=[True]+data[1:]),'MIG-'+bare):
        rejected(lambda value=value:uuidfn(value,NativeUUID))
    execute=next(n for n in ast.parse(new).body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    begin=next(i for i,n in enumerate(execute.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='actual_uuid')
    nodes=execute.body[begin:begin+4]
    ns=dict(vars(worker),torch=NS(_C=NS(_CUuuid=NativeUUID)),props=NS(uuid=NativeUUID(),major=12,minor=0),rank=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'source_UUID_guard','exec'),ns)
    assert ns['normalized_uuid']==worker.PAIR[0] and json.loads(json.dumps(ns['device_uuid']))['raw_bytes']==data
    bad=dict(ns,rank=1);rejected(lambda:exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'wrong_rank_UUID','exec'),bad))
    prep=json.loads(source(H/(P+'preparation-v1.json')));assert worker.PREP==H/(P+'preparation-v1.json')
    assert prep['future_command'][6]==str(H/(P+'worker-v1.py'))
    positive=physical(prep)
    def wrongboot(config,ram):config['boot_id']='stale'
    def missing(config,ram):pass
    missing.missing_FD=True
    def wrongsha(config,ram):pass
    wrongsha.wrong_SHA=True
    for control in (wrongboot,missing,wrongsha):rejected(lambda control=control:physical(prep,control))
    launch=load(LAUNCH);prior=list(sys.argv);stdout=io.StringIO()
    try:
        sys.argv=[str(LAUNCH)]
        with redirect_stdout(stdout):launch.main()
    finally:sys.argv=prior
    assert json.loads(stdout.getvalue())==dict(default_off=True,actions=0)
    output=dict(schema='grpo31_native_TP2_UUID_and_root_launcher_source_proof_v1',passed=True,source_review_passed=True,
        gates=['Exact canonical UUID AST from earned B1 V2 provider','Whole native worker inverse: UUID comparison/JSON and owned PREP identity only',
            'Native16-byte UUID actual guard/JSON rank identity','Unchanged native pair/cost/readiness/backend/retirement source scope',
            'Real root launcher main/read/create→exact torchrun command under RAM authority/FDs',
            'Issued permit preserves parentPID/start/currentboot/cost and reaches actual worker authority',
            'Wrong boot/missing inherited descriptor/wrong config SHA/old worker fail before exec',
            'Root launcher physical default off'],
        negatives=9,positive=positive,worker=ref(H/(P+'worker-v1.py')),preparation=ref(H/(P+'preparation-v1.json')),launcher=ref(LAUNCH),
        actual_framework_GPU_library_metadata_payload_queue_service_lease_actions=0,
        retained_native_controls=ref(H/(OLD+'proof-v1.json')),optional_binary_and_actual_loaded_import_closure_held=True,
        runtime_native_graph_IPC_NCCL_actor_fit_numerical_quality_cycle_performance_held=True,
        scope='Root config/metadata/proc/FD/affinity/flock/exec strictly RAM; actual launcher read/create/command and actual worker authority/UUID bodies executed. No actual lock or library/API action.',
        resource=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    out=H/(P+'proof-v1.json');assert not out.exists();out.write_text(json.dumps(output,indent=2,sort_keys=True)+'\n');print(json.dumps(dict(passed=True,gates=8,negatives=9,resource=output['resource'])))

if __name__=='__main__':main()
