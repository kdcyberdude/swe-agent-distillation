"""Allocation-only source inverse and changed-rootingress CPU proof; no frameworks."""
import ast, fcntl, hashlib, importlib.util, json, os, pathlib, resource, subprocess, sys, tempfile, textwrap, time, types
H=pathlib.Path(__file__).resolve().parent
def load(path):
    spec=importlib.util.spec_from_file_location(path.stem,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def run():
    started=time.monotonic();checks=[]
    worker=load(H/'baseline32k-TP4-current-fabric-worker-v2.py');prior=load(H/'baseline32k-TP4-current-fabric-worker-v1.py')
    controller=load(H/'baseline32k-TP4-current-fabric-controller-v2.py');old_controller=load(H/'baseline32k-TP4-current-fabric-controller-v1.py')
    def replace_constants(text,values):
        lines=text.splitlines(keepends=True)
        for node in reversed(ast.parse(text).body):
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in values:
                name=node.targets[0].id;lines[node.lineno-1:node.end_lineno]=[name+' = '+repr(values[name])+'\n']
        return ''.join(lines)
    def functions(text):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    oldw=(H/'baseline32k-TP4-current-fabric-worker-v1.py').read_text();neww=(H/'baseline32k-TP4-current-fabric-worker-v2.py').read_text()
    assert replace_constants(oldw,{'PHYSICAL':worker.PHYSICAL,'UUIDS':worker.UUIDS,'SMS':worker.SMS})==replace_constants(neww,{'PHYSICAL':worker.PHYSICAL,'UUIDS':worker.UUIDS,'SMS':worker.SMS})
    assert functions(oldw)==functions(neww)
    assert worker.PHYSICAL==[1,2,3,4] and worker.SMS==[(12,0),(8,9),(8,9),(8,9)]
    oldc=(H/'baseline32k-TP4-current-fabric-controller-v1.py').read_text();newc=(H/'baseline32k-TP4-current-fabric-controller-v2.py').read_text()
    changes=[('baseline32k-TP4-current-fabric-worker-v1.py','baseline32k-TP4-current-fabric-worker-v2.py'),('baseline32k-TP4-current-fabric-PREP-v1.json','baseline32k-TP4-current-fabric-PREP-v2.json'),(old_controller.WORKER_SHA,controller.WORKER_SHA),(old_controller.PREP_SHA,controller.PREP_SHA),('baseline32k_TP4_current_fabric_controller_v1','baseline32k_TP4_current_fabric_controller_v2')]
    for before,after in changes:assert oldc.count(before)==1;oldc=oldc.replace(before,after)
    fields={'PHYSICAL':controller.PHYSICAL,'UUIDS':controller.UUIDS,'LABEL':controller.LABEL}
    assert replace_constants(oldc,fields)==replace_constants(newc,fields)
    assert functions(oldc)==functions(newc)
    assert sha(controller.WORKER)==controller.WORKER_SHA and sha(controller.PREP)==controller.PREP_SHA
    checks.append('Exact allocation/source-identity inverse; all normalized function ASTs unchanged')
    plan=dict(root_authorized_once=True,source_review_passed=True,dispatch_allowed=True,boot_id='CPU',issued_unix=100,expires_unix=200,physical_GPUs=worker.PHYSICAL,GPU_UUIDs=worker.UUIDS,excluded_GPU=6,consumer_seconds=60,parent_seconds=80,queue_seconds=90,diagnostic_only=True,no_model=True,no_CPU_tensor_transport=True)
    for rank in range(4):worker.validate(plan,rank,'CPU',101)
    def rejects(call):
        try:call()
        except AssertionError:return
        raise AssertionError('Expected changed-allocation rejection')
    for fields in ({'physical_GPUs':prior.PHYSICAL},{'GPU_UUIDs':prior.UUIDS},{'GPU_UUIDs':list(reversed(worker.UUIDS))}):rejects(lambda fields=fields:worker.validate({**plan,**fields},0,'CPU',101))
    for rank in range(4):
        props=types.SimpleNamespace(uuid=worker.UUIDS[rank],major=worker.SMS[rank][0],minor=worker.SMS[rank][1])
        torch=types.SimpleNamespace(set_num_threads=lambda n:None,cuda=types.SimpleNamespace(device_count=lambda:4,get_device_properties=lambda r:props,can_device_access_peer=lambda i,j:True))
        scope=dict(torch=torch,local_rank=rank,uuids=worker.UUIDS,EXPECTED_SMS=worker.SMS)
        exec(textwrap.dedent(worker.DEVICE_BLOCK),scope)
        props.major=99;rejects(lambda:exec(textwrap.dedent(worker.DEVICE_BLOCK),scope));props.major=worker.SMS[rank][0]
        props.uuid=prior.UUIDS[0];rejects(lambda:exec(textwrap.dedent(worker.DEVICE_BLOCK),scope))
    checks.append('New four-rank SM/UUID/source allocation guards and old/reversed-group rejection')
    with tempfile.TemporaryDirectory(prefix='tp4-freegroup-proof-') as name:
        root=pathlib.Path(name);controller.ROOT=root;lab=root/'grpo_workstation_lab/orchestration';(lab/'gpu-leases').mkdir(parents=True)
        streams=[]
        for path,mode in [(lab/'lease.lock',fcntl.LOCK_SH)]+[(lab/'gpu-leases'/(uuid+'.lock'),fcntl.LOCK_EX) for uuid in worker.UUIDS]:
            stream=path.open('a+');fcntl.flock(stream,mode|fcntl.LOCK_NB);streams.append(stream)
        ap=root/'ap.json';ap.write_text('{}');job=root/controller.LABEL;job.mkdir()
        queued=dict(kind='diagnostic',gpus=worker.PHYSICAL,timeout_seconds=90,cpu_threads=4,max_ram_gib=8,source_sha256={str(ap):sha(ap)})
        def writeq(group):
            queued['gpus']=group;raw=json.dumps(queued).encode();(job/'job.json').write_bytes(raw)
            launch=dict(pid=os.getpid(),job_sha256=hashlib.sha256(raw).hexdigest(),source_sha256=queued['source_sha256'],uuids=worker.UUIDS,boot_id='CPU',cores=[8,9,10,11]);(job/'launch.json').write_text(json.dumps(launch))
        admission=dict(queue_label=controller.LABEL,source_sha256={},boot_id='CPU');old_aff=os.sched_getaffinity;old_env=os.environ.get('CUDA_VISIBLE_DEVICES')
        try:
            os.sched_getaffinity=lambda pid:{8,9,10,11};os.environ['CUDA_VISIBLE_DEVICES']=','.join(worker.UUIDS);writeq(worker.PHYSICAL)
            result=controller.queue_and_lease_gate(job/'worker',admission,ap);assert len(result['owned_lease_FDs'])==5
            writeq(prior.PHYSICAL);rejects(lambda:controller.queue_and_lease_gate(job/'worker',admission,ap));writeq(worker.PHYSICAL)
            fcntl.flock(streams[-1],fcntl.LOCK_UN);rejects(lambda:controller.queue_and_lease_gate(job/'worker',admission,ap))
        finally:
            os.sched_getaffinity=old_aff
            if old_env is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
            else:os.environ['CUDA_VISIBLE_DEVICES']=old_env
            for stream in streams:stream.close()
        checks.append('Actual complete new-group queue gate with five temporary own FDs; wrong group and unheld GPU4 reject')
    for path in (controller.WORKER,H/'baseline32k-TP4-current-fabric-controller-v2.py'):
        result=subprocess.run([sys.executable,'-B',str(path)],capture_output=True,text=True,check=True);assert json.loads(result.stdout)['default_off'] is True
    checks.append('Both actual default-off invocations passed without GPU/Docker/queue actions')
    return dict(schema=2,passed=True,checks=checks,seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,worker_sha256=controller.WORKER_SHA,controller_sha256=sha(H/'baseline32k-TP4-current-fabric-controller-v2.py'),PREP_sha256=controller.PREP_SHA,CPUproof_source_sha256=sha(pathlib.Path(__file__)),physical_GPUs=worker.PHYSICAL,UUIDs=worker.UUIDS,SMs=worker.SMS,retained_worker_math_proof=dict(path=str(H/'baseline32k-TP4-current-fabric-CPUproof-v1.json'),sha256=sha(H/'baseline32k-TP4-current-fabric-CPUproof-v1.json'),reused_identical_function_AST=True),retained_controller_facades=dict(path=str(H/'baseline32k-TP4-current-fabric-controller-CPUproof-v1.json'),sha256=sha(H/'baseline32k-TP4-current-fabric-controller-CPUproof-v1.json'),scope='Unchanged functions; only the changed group gate was re-executed'),qualification=dict(CPU_source_allocation_route=True,actual_GPU_NCCL=False,actual_direct_transport=False,whole_training_MFU=False,performance_comparable_to_original_group=False))
if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3));result=run();out=H/'baseline32k-TP4-current-fabric-CPUproof-v2.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'passed':True,'seconds':result['seconds'],'checks':len(result['checks'])}))
