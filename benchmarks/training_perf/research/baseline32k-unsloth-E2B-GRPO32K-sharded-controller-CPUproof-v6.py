"""CPU-only source and temporary output-routing proof; no actual admissions."""
import ast, fcntl, hashlib, inspect, json, os, subprocess, sys, tempfile, types
from pathlib import Path
controller=__import__('baseline32k-unsloth-E2B-GRPO32K-sharded-controller-v6')
HERE=Path(__file__).resolve().parent
assert os.sched_getaffinity(0)=={44}
checks=[]
def check(name,value):
    assert value,name
    checks.append(dict(check=name,passed=True))
def pin(path):
    raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
real_os=os
with tempfile.TemporaryDirectory(prefix='small6-output-proof-') as temporary:
    temp=Path(temporary)
    def fixture(label):
        directory=temp/label;directory.mkdir()
        project=directory/'project';(project/'benchmarks/results/training_perf').mkdir(parents=True)
        base=directory/'nvme';base.mkdir(mode=0o770);base.chmod(0o770)
        resource=directory/'resource.json'
        resource.write_text(json.dumps(dict(base=str(base),only_NEW_job_outputs=True,retained_inputs_and_old_outputs_moved=False,storage_device=base.stat().st_dev)))
        digest=hashlib.sha256(resource.read_bytes()).hexdigest()
        fake_os=types.SimpleNamespace(getuid=real_os.getuid,getgid=real_os.getgid,statvfs=lambda p:types.SimpleNamespace(f_bavail=16*2**30,f_frsize=1))
        scope=dict(vars(controller),ROOT=project,DURABLE_BASE=base,STORAGE_RESOURCE=resource,STORAGE_RESOURCE_SHA=digest,os=fake_os)
        exec(compile(ast.parse(inspect.getsource(controller.prepare_durable)),'<actual-new-output-helper>','exec'),scope)
        plan=dict(durable_storage_base=str(base),source_sha256={str(resource):digest})
        return directory,project,base,resource,plan,scope
    directory,project,base,resource,plan,scope=fixture('positive')
    with_mask=real_os.umask(0o077)
    try:durable,link,record=scope['prepare_durable'](plan)
    finally:real_os.umask(with_mask)
    check('actual new job/work0770 under approved base with project symlink',durable==base/controller.OWNER and link==project/'benchmarks/results/training_perf'/controller.OWNER and link.is_symlink() and link.resolve()==durable and all((x.stat().st_mode&0o777)==0o770 for x in [durable,durable/'work']))
    check('actual temporary UID/GID/device retained and output record exact',record['UID']==record['GID']==1000 and record['storage_device']==base.stat().st_dev and record['actual_output_path']==str(durable) and record['project_result_link']==str(link) and record['retained_inputs_and_old_outputs_moved'] is False)
    def negative(label,mutate):
        directory,project,base,resource,plan,scope=fixture(label)
        mutate(directory,project,base,resource,plan,scope)
        before={str(x): (x.is_symlink(),real_os.readlink(x) if x.is_symlink() else None) for x in directory.rglob('*')}
        try:scope['prepare_durable'](plan)
        except AssertionError:pass
        else:raise AssertionError(label)
        after={str(x): (x.is_symlink(),real_os.readlink(x) if x.is_symlink() else None) for x in directory.rglob('*')}
        check('negative '+label+' rejected before mutation',before==after)
    negative('foreign-base',lambda d,p,b,r,a,s:a.update(durable_storage_base=str(d/'foreign')))
    negative('existing-durable',lambda d,p,b,r,a,s:(b/controller.OWNER).mkdir())
    negative('existing-project-directory',lambda d,p,b,r,a,s:(p/'benchmarks/results/training_perf'/controller.OWNER).mkdir())
    negative('existing-dangling-project-symlink',lambda d,p,b,r,a,s:(p/'benchmarks/results/training_perf'/controller.OWNER).symlink_to(d/'foreign'))
    negative('wrong-base-mode',lambda d,p,b,r,a,s:b.chmod(0o777))
    negative('unbound-resource-proof',lambda d,p,b,r,a,s:a['source_sha256'].update({str(r):'wrong'}))
    negative('insufficient-output-free-floor',lambda d,p,b,r,a,s:setattr(s['os'],'statvfs',lambda path:types.SimpleNamespace(f_bavail=8*2**30+256*2**20,f_frsize=1)))
    def stale_device(d,p,b,r,a,s):
        value=json.loads(r.read_text());value['storage_device']+=1;r.write_text(json.dumps(value));digest=hashlib.sha256(r.read_bytes()).hexdigest();s['STORAGE_RESOURCE_SHA']=digest;a['source_sha256'][str(r)]=digest
    negative('stale-storage-device',stale_device)
with tempfile.TemporaryDirectory(prefix='small6-owned-FD-proof-') as temporary:
    root=Path(temporary);lab=root/'grpo_workstation_lab/orchestration';(lab/'gpu-leases').mkdir(parents=True)
    global_path=lab/'lease.lock';global_path.touch()
    uuids=['GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7','GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c']
    gpu_paths=[lab/'gpu-leases'/(u+'.lock') for u in uuids]
    for path in gpu_paths:path.touch()
    job=root/controller.OWNER;job.mkdir();ap=root/'syntheticAP.json';ap.write_text('{}');output=job/'worker'
    queued=dict(gpus=[3,4],timeout_seconds=1000,kind='diagnostic',cpu_threads=4,source_sha256={str(ap):hashlib.sha256(ap.read_bytes()).hexdigest()})
    raw=json.dumps(queued).encode();(job/'job.json').write_bytes(raw)
    launch=dict(pid=os.getpid(),job_sha256=hashlib.sha256(raw).hexdigest(),source_sha256=queued['source_sha256'],uuids=uuids,cores=[0,1,2,3]);(job/'launch.json').write_text(json.dumps(launch))
    scope=dict(vars(controller),ROOT=root,AP=ap);exec(compile(ast.parse(inspect.getsource(controller.queue_ingress)),'<actual-small6-own-FDs>','exec'),scope);ingress=scope['queue_ingress'];plan=dict(queue_label=controller.OWNER,GPU_UUIDs=uuids)
    def leases(global_held=True):
        handles=[global_path.open('r'),*[p.open('r') for p in gpu_paths]]
        if global_held:fcntl.flock(handles[0],fcntl.LOCK_SH|fcntl.LOCK_NB)
        for handle in handles[1:]:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return handles
    handles=leases()
    try:
        row=ingress(output,plan);check('actual own globalREAD andGPU3/4WRITE threeFDs accepted',row['requested_lock_count']==3 and row['all_requested_locks_held'] and sorted(x['mode'] for x in row['inherited_lease_lock_info'].values())==['READ','WRITE','WRITE'])
        for label,key,value in [('wrong-GPU','gpus',[0,1]),('wrong-deadline','timeout_seconds',900),('performance-kind','kind','performance')]:
            q=dict(queued);q[key]=value;r=json.dumps(q).encode();(job/'job.json').write_bytes(r);(job/'launch.json').write_text(json.dumps(dict(launch,job_sha256=hashlib.sha256(r).hexdigest())))
            try:ingress(output,plan)
            except AssertionError:check('negative '+label+' rejected',True)
            else:raise AssertionError(label)
        (job/'job.json').write_bytes(raw);(job/'launch.json').write_text(json.dumps(launch))
    finally:
        for handle in handles:handle.close()
    child=subprocess.Popen([sys.executable,'-c',"import fcntl,sys;p=open(sys.argv[1],'r');fcntl.flock(p,fcntl.LOCK_SH);print('READY',flush=True);sys.stdin.read()",str(global_path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    assert child.stdout.readline()=='READY\n';handles=leases(False)
    try:
        try:ingress(output,plan)
        except AssertionError:check('foreign globalSH cannot qualify unheld own inheritedFD',True)
        else:raise AssertionError('foreign SH masking')
    finally:
        for handle in handles:handle.close()
        child.communicate('',timeout=5)

current=Path(controller.__file__).read_text();parent=(HERE/'baseline32k-unsloth-E2B-GRPO32K-sharded-controller-v5.py').read_text()
def fn(text,name):
    return ast.get_source_segment(text,next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name==name))
check('entire OWN-FD queue ingress body byte-identical',fn(current,'queue_ingress')==fn(parent,'queue_ingress'))
restored=current.replace(fn(current,'prepare_durable')+'\n\n\n','',1)
resource_constants="DURABLE_BASE = Path('/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197')\nSTORAGE_RESOURCE = HERE/'baseline32k-new-output-NVMe-resource-v1.json'\nSTORAGE_RESOURCE_SHA = '"+controller.STORAGE_RESOURCE_SHA+"'\n"
assert resource_constants in restored;restored=restored.replace(resource_constants,'',1)
for after,before in [
    ('baseline32k-unsloth-E2B-GRPO32K-sharded-admitted-v6.json','baseline32k-unsloth-E2B-GRPO32K-sharded-admitted-v5.json'),
    ("NAME = 'gemma-swe-unsloth-e2b-grpo32k-sharded-v6'","NAME = 'gemma-swe-unsloth-e2b-grpo32k-sharded-v5'"),
    ("OWNER = 'baseline32k-unsloth-E2B-GRPO32K-sharded-v6'","OWNER = 'baseline32k-unsloth-E2B-GRPO32K-sharded-v5'"),
    ('BASELINE32K_UNSLOTH_E2B_SHARDED_V6_ROOT_ALLOWED','BASELINE32K_UNSLOTH_E2B_SHARDED_V5_ROOT_ALLOWED'),
    ('    durable = None',"    durable = ROOT/'benchmarks/results/training_perf/baseline32k-unsloth-E2B-GRPO32K-sharded-v5'"),
    ("        durable, project_link, storage = prepare_durable(plan)\n        record['durable_storage'] = storage\n","        assert not durable.exists()\n        durable.mkdir(mode=0o770)\n        durable.chmod(0o770)\n        (durable/'work').mkdir(mode=0o770)\n        (durable/'work').chmod(0o770)\n")]:
    assert restored.count(after)==1,after;restored=restored.replace(after,before,1)
check('whole frozen parent5 inverse except named identity/storage deltas',restored==parent)
large7=(HERE/'baseline32k-unsloth-large-GRPO32K-sharded-controller-v7.py').read_text()
small_helper=fn(current,'prepare_durable').replace('8*2**30 + 512*2**20','8*2**30 + 2*2**30',1).replace('required_free_bytes=8*2**30 + 512*2**20','required_free_bytes=10*2**30',1)
check('NVMe helper exact inverse to actual large7 except512MiB budget floor',small_helper==fn(large7,'prepare_durable'))

check('hard approved NVMe base and retained root resource proof pin',str(controller.DURABLE_BASE)=='/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197' and pin(controller.STORAGE_RESOURCE)['sha256']==controller.STORAGE_RESOURCE_SHA)
check('original CPU affinity/UUID2/diagnostic and900-980-1000/48GiB budget routes retained',all(x in current for x in ["queued['gpus'] == [3, 4]","queued['kind'] == 'diagnostic'","queued['timeout_seconds'] == 1000","deadline = began + 980","'900s'","'--memory', '48g'","['cores']","BASELINE32K_EXPECTED_CPU_IDS=','.join(map(str, CPU_CORES))"]))
check('original noDAC cap/perfile384MiB and aggregate512MiB guards unchanged',all(x in current for x in ["'--ulimit', 'fsize=402653184:402653184'","'--cap-drop', 'ALL'","footprint(durable) <= 512*2**20","result.get('actual_global_step') == 2","result.get('verified_genuine_GRPO_updates', 0) >= 1"]) and "'--cap-add'" not in current)
check('Docker /output binds actual durable path and noHOME overrides',"'--mount', 'type=bind,source='+str(durable)+',target=/output'" in current and "('HOME', 'CODEX_HOME')" in current)
p=subprocess.run([sys.executable,'-B',controller.__file__],capture_output=True,text=True,timeout=10)
check('actual default-off zeroDocker/GPU',p.returncode==0 and json.loads(p.stdout)['Docker_GPU_calls']==0 and not p.stderr)
report=dict(schema='baseline32k_unsloth_E2B_controller_CPUproof_v6',passed=True,controller=pin(Path(controller.__file__)),parent=pin(HERE/'baseline32k-unsloth-E2B-GRPO32K-sharded-controller-v5.py'),storage_resource=pin(controller.STORAGE_RESOURCE),checks=checks,resources=dict(CPU=44,RAM_limit_MiB=2048,GPU_Docker_AP_queue_actions=0,framework_imports=0,model_tensor_payload_bytes_read=0,real_NVMe_or_project_outputs_created=0),scope='Actual new-output helper executed on realtemporary directories/symlinks/privateumask with synthetic capacity and exact source proof. Actual temporary OWN-FD positive/foreignSH negatives; inherited affinity/GPU/cap/lifetime/cleanup body unchanged. Runtime NVMe container writes/lease ingress remain actual admission outcomes.',expected_AP_keys=['durable_storage_base','source_sha256','worker','GPU_UUIDs','allowed_CPU_ids','queue_label','read_only_model_mounts','environment','root_authorized_once','source_review_passed','dispatch_allowed','boot_id'])
output=HERE/'baseline32k-unsloth-E2B-GRPO32K-sharded-controller-CPUproof-v6.json';assert not output.exists();output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(pin(output)))
