"""CPU controller contract and owned subprocess cleanup; no AP/permit dispatch."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
P = 'grpo31-astra-resident-vjp-root-handoff-resume-20261011-'
CONTROLLER = HERE/(P+'controller-v1.py')
spec = importlib.util.spec_from_file_location('_controller_proof', CONTROLLER)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def rejected(call):
    try:
        call()
    except (ValueError, KeyError):
        return
    raise AssertionError('Invalid controller metadata admitted')


negative = 0
with tempfile.TemporaryDirectory(prefix=P+'CPU-') as directory:
    output = Path(directory)/'new'
    ap = dict(schema='grpo31_resident_vjp_controller_root_delegation_v1', root_authorized_once=True,
        synthetic_only=True, source_library_closure_approved=True, boot_id='CPU_ONLY_BOOT', issued_unix=100,
        expires_unix=200, limits=copy.deepcopy(module.LIMITS), queued_gpu_uuid=module.UUID, cpu=45,
        output_directory=str(output), source_sha256={str(CONTROLLER):'own',str(module.WORKER):'worker',str(module.OPERATION):'op'},
        independent_review={'sha256':'review'},library_authority={'sha256':'library'},lease_authority={'sha256':'lease'})
    def validate(value=ap, **overrides):
        kwargs=dict(own_sha='own', boot='CPU_ONLY_BOOT', now=150, cpu={45}, cvd=module.UUID, output=output)
        kwargs.update(overrides)
        return module.validate(value, **kwargs)
    validate()
    for key, value in (('root_authorized_once',False),('source_library_closure_approved',False),('boot_id','stale'),
                       ('expires_unix',149),('queued_gpu_uuid','GPU-other'),('cpu',44),('source_sha256',{})):
        bad=copy.deepcopy(ap);bad[key]=value
        rejected(lambda:validate(bad));negative+=1
    rejected(lambda:validate(cpu={44,45}));negative+=1
    rejected(lambda:validate(cvd=''));negative+=1
    bad=copy.deepcopy(ap);bad['limits']['physical_gpu']=6
    rejected(lambda:validate(bad));negative+=1
    parent=dict(pid=100, start_ticks=55, cgroup='CPU_ONLY_CGROUP', boot_id='CPU_ONLY_BOOT')
    permit=module.make_permit(ap,parent,150,output)
    assert permit['parent_identity']==parent and permit['worker_cgroup']==parent['cgroup']
    assert permit['expires_unix']==330 and permit['wall_seconds']==120 and permit['physical_gpu']==0
    assert permit['output']==str(output/'result.json')
    # RAM-only constructed permit is never written or passed to a worker.
    path=Path(directory)/'metadata.json';path.write_text('{"passed": true}')
    raw=path.read_bytes();ref=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    assert module.Reader().linked(ref)=={'passed':True}
    rejected(lambda:module.Reader().linked({**ref,'sha256':'0'*64}));negative+=1
    rejected(lambda:module.Reader().read(path,cap=2));negative+=1
    output.mkdir();rejected(validate);negative+=1

# Integer host proof establishes the packed unsigned nibble convention only.
for offset in range(16):
    values=[(offset+i)%16 for i in range(8)]
    unsigned=sum(value<<(4*i) for i,value in enumerate(values))
    signed=unsigned if unsigned<2**31 else unsigned-2**32
    assert [(signed>>(4*i))&15 for i in range(8)]==values

default=subprocess.run(['uv','run','--no-project','--offline',str(CONTROLLER)],
                       capture_output=True,text=True,timeout=20)
assert default.returncode==0 and 'DEFAULT_OFF' in default.stdout
# Real CPU-only process group: no framework, GPU, AP or queue involved.
process=subprocess.Popen(['/bin/sleep','10'],start_new_session=True)
assert os.getpgid(process.pid)==process.pid
assert module.drain_group(process) is True and process.poll() is not None

report=dict(schema='grpo31_resident_vjp_controller_CPU_proof_v1',passed=True,negative_cases=negative,
    physical_default_off=True,integer_packing_cases=16,RAM_only_permit_parent_cgroup_expiration_join=True,
    actual_owned_CPU_process_group_cleanup=True,actual_GPU_calls=0,framework_imports=0,
    actual_root_AP_or_worker_permit_issued=False,actual_GPU_semantics_qualified=False,
    scope='CPU contract and actual CPU subprocess cleanup only; no synthetic numerical mock is GPU evidence')
module.write(HERE/(P+'proof-v1.json'),report)
print(json.dumps(report))
