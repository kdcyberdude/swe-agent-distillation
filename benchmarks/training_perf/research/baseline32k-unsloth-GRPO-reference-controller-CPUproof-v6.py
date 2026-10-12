"""CPU-only owned-FD queue ingress proof on temporary synthetic jobs."""
import ast,fcntl,hashlib,inspect,json,os,subprocess,sys,tempfile,types
from pathlib import Path
controller=__import__('baseline32k-unsloth-GRPO-reference-controller-v6')
HERE=Path(__file__).resolve().parent
assert os.sched_getaffinity(0)=={43}
checks=[]
def check(name,value):assert value,name;checks.append(dict(check=name,passed=True))
def pin(p):
    r=p.read_bytes();return dict(path=str(p),bytes=len(r),sha256=hashlib.sha256(r).hexdigest())
with tempfile.TemporaryDirectory(prefix='reference6-ingress-proof-') as temp:
    root=Path(temp);lab=root/'grpo_workstation_lab/orchestration';(lab/'gpu-leases').mkdir(parents=True)
    global_path=lab/'lease.lock';gpu_path=lab/'gpu-leases'/(controller.UUID+'.lock');global_path.touch();gpu_path.touch()
    job=root/controller.OWNER;job.mkdir();ap=root/'syntheticAP.json';ap.write_text('{}');output=job/'worker'
    raw=json.dumps(dict(gpus=[2],timeout_seconds=7200,kind='diagnostic',cpu_threads=4,source_sha256={str(ap):hashlib.sha256(ap.read_bytes()).hexdigest()})).encode()
    (job/'job.json').write_bytes(raw);queued=json.loads(raw)
    launch=dict(pid=os.getpid(),job_sha256=hashlib.sha256(raw).hexdigest(),source_sha256=queued['source_sha256'],uuids=[controller.UUID],cores=[4,5,6,7]);(job/'launch.json').write_text(json.dumps(launch))
    plan=dict(queue_label=controller.OWNER,GPU_UUIDs=[controller.UUID])
    scope=dict(vars(controller),ROOT=root,AP=ap);exec(compile(ast.parse(inspect.getsource(controller.queue_ingress)),'<actual-own-FD-ingress>','exec'),scope);ingress=scope['queue_ingress']
    def pair(global_lock=True,gpu_lock=True):
        a=global_path.open('r');z=gpu_path.open('r')
        if global_lock:fcntl.flock(a,fcntl.LOCK_SH|fcntl.LOCK_NB)
        if gpu_lock:fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return a,z
    a,z=pair()
    try:
        r=ingress(output,plan);check('actual ownGLOBAL READ andGPU2 WRITE descriptors accepted',r['requested_lock_count']==2 and r['all_requested_locks_held'] and set(x['mode'] for x in r['inherited_lease_lock_info'].values())=={'READ','WRITE'})
        for label,key,value in [('wrong physicalGPU','gpus',[3]),('performance kind blocks concurrency','kind','performance'),('wrong deadline','timeout_seconds',1000),('wrong CPUs','cpu_threads',3)]:
            changed=dict(queued);changed[key]=value;rraw=json.dumps(changed).encode();(job/'job.json').write_bytes(rraw);newlaunch=dict(launch,job_sha256=hashlib.sha256(rraw).hexdigest());(job/'launch.json').write_text(json.dumps(newlaunch))
            try:ingress(output,plan)
            except AssertionError:check('negative '+label,True)
            else:raise AssertionError(label)
        (job/'job.json').write_bytes(raw);(job/'launch.json').write_text(json.dumps(dict(launch,pid=os.getpid()+1)))
        try:ingress(output,plan)
        except AssertionError:check('negative wrong queuePID',True)
        else:raise AssertionError('PID')
    finally:a.close();z.close()
    (job/'launch.json').write_text(json.dumps(launch))
    # An unrelated SH holder makes the old EX probe fail, but cannot qualify
    # this process's unheld inherited global descriptor.
    child=subprocess.Popen([sys.executable,'-c',"import fcntl,sys;p=open(sys.argv[1],'r');fcntl.flock(p,fcntl.LOCK_SH);print('READY',flush=True);sys.stdin.read()",str(global_path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    assert child.stdout.readline()=='READY\n';a,z=pair(global_lock=False)
    try:
        try:ingress(output,plan)
        except AssertionError:check('negative foreignSH cannot mask unheld ownGLOBAL FD',True)
        else:raise AssertionError('foreign SH masking')
    finally:a.close();z.close();child.communicate('',timeout=5)
    a,z=pair(gpu_lock=False)
    try:
        try:ingress(output,plan)
        except (AssertionError,ValueError):check('negative unheld GPU2 FD rejected',True)
        else:raise AssertionError('GPU lease')
    finally:a.close();z.close()
    # Execute the actual gate using the retained root AP5 mounts and exact
    # validated33 manifest. Only metadata/text is read; no checkpoint bodies.
    previous_AP=HERE/'baseline32k-unsloth-GRPO-reference-admitted-v5.json'
    manifest=HERE/'baseline32k-unsloth-GRPO-reference-resume-manifest-v1.json'
    digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert digest=='d3cbab4175e753ce346c280be48048312718ee45002716cc771eb2770fd87ed2'
    worker=str(HERE/'baseline32k-unsloth-GRPO-reference-worker-v5.py');prep=str(HERE/'baseline32k-unsloth-GRPO-reference-PREP-v5.json')
    oldAP=json.loads(previous_AP.read_text());sources=dict(oldAP['source_sha256'])
    sources.update({worker:'f23a476185c20c7bc6b716ee11e53a1599124f78b729394a1e571283eef39a3e',prep:'b9327dd60e057ebd4c09353b111e2caafb7c29b4d5a460c82248776236ead1f9',str(manifest):digest})
    mounts=[dict(item) for item in oldAP['read_only_model_mounts']]
    previous=controller.ROOT/'benchmarks/results/training_perf/baseline32k-unsloth-GRPO-reference-v5'
    mounts.extend([
        dict(host_path=str(HERE/'baseline32k-unsloth-GRPO-reference-worker-v4.py'),container_path='/input/baseline32k-unsloth-GRPO-reference-worker-v4.py'),
        dict(host_path=str(manifest),container_path='/input/resume-manifest.json'),
        dict(host_path=str(previous/'reference.json'),container_path='/input/previous-reference.json'),
        dict(host_path=str(previous/'work/checkpoints/final-partial'),container_path='/input/previous-checkpoint'),
    ])
    data=dict(worker=dict(path=worker,sha256=sources[worker]),source_sha256=sources,resume_manifest=dict(path=str(manifest),sha256=digest),read_only_model_mounts=mounts)
    controller.resume_gate(data);check('actual AP5 model/sidecars mounts and validated33 manifest accepted',True)
    for label,mutate in [
        ('duplicate mount',lambda d:d['read_only_model_mounts'].append(dict(mounts[0]))),
        ('missing readonly checkpoint target',lambda d:d.update(read_only_model_mounts=[m for m in d['read_only_model_mounts'] if m['container_path']!='/input/previous-checkpoint'])),
        ('wrong worker SHA',lambda d:d['worker'].update(sha256='wrong')),
        ('fictional model target rejected',lambda d:d['read_only_model_mounts'][0].update(container_path='/model')),
        ('missing official sidecars target',lambda d:d.update(read_only_model_mounts=[m for m in d['read_only_model_mounts'] if m['container_path']!='/official-sidecars'])),
        ('missing sidecars manifest target',lambda d:d.update(read_only_model_mounts=[m for m in d['read_only_model_mounts'] if m['container_path']!='/input/sidecars.json'])),
    ]:
        d=json.loads(json.dumps(data));mutate(d)
        try:controller.resume_gate(d)
        except AssertionError:check('negative '+label,True)
        else:raise AssertionError(label)
s=Path(controller.__file__).read_text();inverse=json.loads((HERE/'baseline32k-unsloth-GRPO-reference-controller-source-inverse-v6.json').read_text())
parent=(HERE/'baseline32k-unsloth-GRPO-reference-controller-v5.py').read_text();parallel=(HERE/'baseline32k-unsloth-E2B-GRPO32K-sharded-controller-v3.py').read_text()
def fn(text,name):return ast.get_source_segment(text,next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name))
current=fn(s,'queue_ingress').replace("queued['gpus'] == [2]","queued['gpus'] == [3, 4]").replace("queued['timeout_seconds'] == 7200","queued['timeout_seconds'] == 1000")
check('exact ownedFD method inverse to E2B3 resource-only',current==fn(parallel,'queue_ingress'))
restored=s.replace(fn(s,'resume_gate')+'\n\n\n','',1)
for before,after in reversed(inverse['pairs']):restored=restored.replace(after,before)
restored=restored.replace(fn(restored,'queue_ingress'),fn(parent,'queue_ingress'),1)
check('whole originalreference5 inverse except explicitnewresume gate',restored==parent)
check('dynamic exact launchcores and Docker/environment affinity routes',all(x in s for x in ["['cores']","set(range(26))","'--cpuset-cpus', ','.join(map(str, CPU_CORES))","BASELINE32K_EXPECTED_CPU_IDS=','.join(map(str, CPU_CORES))","actual['HostConfig']['CpusetCpus'] == ','.join(map(str, CPU_CORES))"]))
check('group1000/noHOME and original7000/7120/48GiB/2GiB bounds',all(x in s for x in ["'--group-add', '1000'","('HOME', 'CODEX_HOME')","'7000s'","deadline = began + 7120","'--memory', '48g'","footprint(durable) <= 2*2**30"]))
check('final100/new67/exactrestoreandgenuine completion guard',all(x in s for x in ["result.get('actual_global_step') == 100","['new_callback_count'] == 67","['restore_identity_verified']","['RNG_restore_verified']","list(range(34, 101))"]))
r=subprocess.run([sys.executable,'-B',controller.__file__],capture_output=True,text=True,timeout=10);check('actualdefaultoff controller zeroDocker/GPU',r.returncode==0 and json.loads(r.stdout)['Docker_GPU_calls']==0 and not r.stderr)
report=dict(schema='baseline32k_unsloth_reference_controller_CPUproof_v6',passed=True,controller=pin(Path(controller.__file__)),checks=checks,scope='Actual owned-FD ingress on realtemporary flockdescriptors with foreignSH masking negative; actual metadata gate on retained AP5 mounts plus validated33 manifest; defaultoff/source inverses. No actual queueauthority/Docker/model/GPU/consumer or restore qualification.',resources=dict(CPU=43,RAM_limit_MiB=2048,GPU_Docker_framework_calls=0,model_tensor_payload_bytes=0,network_bytes=0,lab_leases_touched=0,AP_or_queue_actions=0),expected_AP_keys=['root_authorized_once','source_review_passed','dispatch_allowed','boot_id','GPU_UUIDs','allowed_CPU_ids','queue_label','source_sha256','worker','read_only_model_mounts','environment','resume_manifest'])
p=HERE/'baseline32k-unsloth-GRPO-reference-controller-CPUproof-v6-corrected.json';raw=json.dumps(report,indent=2)+'\n'
if p.exists():assert p.read_text()==raw, 'Retained proof differs; use a new version'
else:p.open('x').write(raw)
print(json.dumps({'proof':pin(p),'controller':report['controller'],'checks':len(checks)}))
