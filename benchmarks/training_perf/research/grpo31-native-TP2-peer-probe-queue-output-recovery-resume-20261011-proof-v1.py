"""Real queue output contract plus narrow launcher recovery, entirely RAM."""
import ast, contextlib, ctypes, hashlib, io, json, os, re, resource, sys, time
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-native-TP2-peer-probe-queue-output-recovery-resume-20261011-'
OLD='grpo31-native-TP2-peer-probe-launch-review-resume-20261011-'

def read(p):
    b=p.read_bytes();assert len(b)<=2*2**20;return b

def ref(p):
    b=read(p);return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def queue_contract():
    raw=read(H.parent/'gpu_queue.py').decode();tree=ast.parse(raw)
    enqueue=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='enqueue')
    dispatch=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Dispatcher')
    launch=next(n for n in dispatch.body if isinstance(n,ast.FunctionDef) and n.name=='launch')
    dirs={'/RAM/queue'};files={'/RAM/provider.py':b'unchanged source'};calls=[];commands=[]
    class RP:
        def __init__(self,p):self.p=str(p)
        def __str__(self):return self.p
        def __truediv__(self,n):return RP(self.p+'/'+str(n))
        def mkdir(self,parents=False,exist_ok=False):
            if self.p in dirs and not exist_ok:raise FileExistsError(self.p)
            if not parents:assert str(Path(self.p).parent) in dirs
            dirs.add(self.p);calls.append(('mkdir',self.p))
        def exists(self):return self.p in dirs or self.p in files
        def read_bytes(self):return files[self.p]
        def write_bytes(self,b):files[self.p]=b
        def read_text(self):assert self.p=='/proc/meminfo';return 'MemAvailable: 100000000 kB\n'
        def open(self,mode):assert mode=='x';files[self.p]=b'';return io.StringIO()
    @contextlib.contextmanager
    def reservation(*args):yield (10,11,12)
    class Stop(BaseException):pass
    def popen(command,**kwargs):
        commands.append(command);assert '/RAM/queue/jobs/fresh-v2/worker' not in dirs;raise Stop()
    g=dict(Path=RP,validate=lambda job:job,write=lambda p,d,**kw:files.__setitem__(str(p),json.dumps(d).encode()),
        time=NS(time_ns=lambda:1),ExitStack=contextlib.ExitStack,reservation=reservation,
        os=NS(sched_getaffinity=lambda _:set(range(4)),environ={}),ROOT=ROOT,UUIDS={0:'UUID0',1:'UUID1'},
        subprocess=NS(Popen=popen,STDOUT=-1))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[enqueue,launch],type_ignores=[])),'actual_queue_output_contract','exec'),g)
    job=dict(label='fresh-v2',source_sha256={'/RAM/provider.py':'pin'},gpus=[0,1],max_ram_gib=4,cpu_threads=4,worker_threads=1,command=['launcher','--output','{output}'])
    g['enqueue'](RP('/RAM/queue'),job)
    assert '/RAM/queue/jobs/fresh-v2' in dirs and '/RAM/queue/jobs/fresh-v2/worker' not in dirs
    dispatcher=NS(lab=RP('/RAM/lab'),queue=RP('/RAM/queue'),running={},sensor=lambda _:dict(active_lab_jobs=[],gpus={i:dict(owners=[],utilization=0,memory_mib=0) for i in (0,1)}))
    try:g['launch'](dispatcher,job,RP('/RAM/queue/ready/job.json'))
    except Stop:pass
    assert commands==[['launcher','--output','/RAM/queue/jobs/fresh-v2/worker']]
    assert '/RAM/queue/jobs/fresh-v2/worker' not in dirs
    return dict(actual_enqueue_creates_job_not_worker=True,actual_launch_substitutes_absent_worker=True,stopped_before_Popen=True)

def main():
    started=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
    a=read(H/(OLD+'worker-v1.py')).decode();b=read(H/(P+'worker-v1.py')).decode()
    old_enum="[(1,'access_supported'),(3,'native_atomics_supported')]";new_enum="[(2,'access_supported'),(3,'native_atomics_supported')]"
    assert b.replace(P,OLD).replace(new_enum,old_enum)==a
    header_path=Path('/usr/local/cuda-13.2/include/cuda.h');header=read(header_path).decode()
    enum={name:int(value,16) for name,value in re.findall(r'CU_DEVICE_P2P_ATTRIBUTE_(PERFORMANCE_RANK|ACCESS_SUPPORTED|NATIVE_ATOMIC_SUPPORTED)\s*=\s*(0x[0-9A-Fa-f]+)',header)}
    assert enum==dict(PERFORMANCE_RANK=1,ACCESS_SUPPORTED=2,NATIVE_ATOMIC_SUPPORTED=3)
    execute=next(n for n in ast.parse(b).body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    loop=next(n for n in execute.body if isinstance(n,ast.For) and ast.unparse(n.target)=='(attr, label)')
    guard=execute.body[execute.body.index(loop)+1]
    assert ast.literal_eval(loop.iter)==[(enum['ACCESS_SUPPORTED'],'access_supported'),(enum['NATIVE_ATOMIC_SUPPORTED'],'native_atomics_supported')]
    calls=[]
    def query(out,attr,rank,peer):
        calls.append((attr,rank,peer));out._obj.value={1:7,2:1,3:0}[attr];return 0
    query_ns=dict(ctypes=ctypes,driver=NS(cuDeviceGetP2PAttribute=query),rank=0,capability={},require=lambda ok,msg:ok or (_ for _ in ()).throw(ValueError(msg)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[loop,guard],type_ignores=[])),'actual_driver_query_source','exec'),query_ns)
    assert calls==[(2,0,1),(3,0,1)] and query_ns['capability']==dict(access_supported=1,native_atomics_supported=0)
    old_execute=next(n for n in ast.parse(a).body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    old_loop=next(n for n in old_execute.body if isinstance(n,ast.For) and ast.unparse(n.target)=='(attr, label)')
    old_ns={**query_ns,'capability':{}}
    try:exec(compile(ast.fix_missing_locations(ast.Module(body=[old_loop,guard],type_ignores=[])),'old_wrong_enum_source','exec'),old_ns)
    except ValueError:pass
    else:raise AssertionError('Old performance-rank query cannot prove access')
    old_launch=H/'grpo31-native-TP2-peer-probe-root-resume-20261011-launch-v1.py';new_launch=H/(P+'launch-v1.py')
    before="    require(args.output == out and out.is_dir(), 'Canonical queue output')"
    after="    require(args.output == out, 'Canonical queue output')\n    out.mkdir(exist_ok=False)\n    require(out.is_dir(), 'Canonical queue output')"
    assert read(new_launch).decode().replace(after,before)==read(old_launch).decode()
    queue=queue_contract()
    fixture_path=H/(OLD+'proof-v1.py');raw=read(fixture_path).decode();m=ModuleType('_retained_TP2_source_fixture');m.__file__=str(fixture_path)
    exec(compile(raw,str(fixture_path),'exec'),vars(m))
    body=ast.get_source_segment(raw,next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='physical'))
    body=body.replace("    config_path=H/(P+'RAM-config.json');", "    dirs={str(out.parent)}\n    if change and getattr(change,'existing',False):dirs.add(str(out))\n    config_path=H/(P+'RAM-config.json');")
    body=body.replace("        def is_dir(self):return self.value==str(out)","        def is_dir(self):return self.value in dirs\n        def mkdir(self,exist_ok=False):\n            assert not exist_ok and self.value==str(out)\n            if self.value in dirs:raise FileExistsError(self.value)\n            assert str(Path(self.value).parent) in dirs\n            dirs.add(self.value)")
    body=body.replace("        if change and getattr(change,'wrong_SHA',False):sys.argv[5]='f'*64", "        if change and getattr(change,'wrong_SHA',False):sys.argv[5]='f'*64\n        if change and getattr(change,'wrong_output',False):sys.argv[-1]='/RAM/wrong-output'")
    m.P=P;m.OLD=OLD;m.LAUNCH=new_launch;exec(compile(body,'queue_output_RAM_fixture','exec'),vars(m))
    prep=json.loads(read(H/(P+'preparation-v1.json')));original=json.loads(read(H/(OLD+'preparation-v1.json')))
    assert prep['job_label']=='grpo31_native_TP2_peer_probe_resume_20261011_v2' and len(prep['source_sha256'])==66 and len(original['source_sha256'])==65
    assert prep['source_sha256'][str(header_path)]=={k:v for k,v in ref(header_path).items() if k!='path'}
    assert prep['limits']==original['limits'] and prep['cases']==original['cases'] and prep['native_environment']==original['native_environment']
    positive=m.physical(prep)
    def existing(c,r):pass
    existing.existing=True
    try:m.physical(prep,existing)
    except FileExistsError:pass
    else:raise AssertionError('Existing canonical worker must fail')
    def wrong(c,r):pass
    wrong.wrong_output=True;m.rejected(lambda:m.physical(prep,wrong))
    launch=m.load(new_launch);stdout=io.StringIO();prior=sys.argv
    try:
        sys.argv=[str(new_launch)]
        with contextlib.redirect_stdout(stdout):launch.main()
    finally:sys.argv=prior
    assert json.loads(stdout.getvalue())==dict(default_off=True,actions=0)
    result=dict(schema='grpo31_native_TP2_queue_output_recovery_source_proof_v1',passed=True,source_review_passed=True,blockers=[],gates=7,negatives=4,
        queue_contract=queue,actual_launcher_RAM_positive=positive,worker=ref(H/(P+'worker-v1.py')),preparation=ref(H/(P+'preparation-v1.json')),launcher=ref(new_launch),
        unchanged_UUID_native_arithmetic_stream_backend_retirement_source=True,source_registry_count=66,sole_added_source=ref(header_path),
        actual_driver_query_AST_and_primary_enum_passed=True,CUDA_enum=enum,
        existing_worker_wrong_output_old_worker_rejected=True,default_off_no_actions=True,
        fixture_scope='Actual queue enqueue/launch bodies with RAM validation/ownership/lease/filesystem and Popen sentinel; actual launcher main/read/create and worker authority with RAM metadata/FDs, initially absent worker. No live operations.',
        actual_framework_GPU_model_library_lease_queue_service_actions=0,all_runtime_fit_numerical_quality_performance_held=True,
        resource=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    out=H/(P+'proof-v1.json');assert not out.exists();out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
