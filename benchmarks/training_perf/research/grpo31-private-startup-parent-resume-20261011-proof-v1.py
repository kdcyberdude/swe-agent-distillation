"""RAM-only execution of actual lease, identity and terminal reconciliation bodies."""
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import resource
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-private-startup-parent-resume-20261011-'


def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    path=HERE/(PREFIX+'parent-v1.py');ns=dict(__name__='_parent_control',__file__=str(path))
    exec(compile(path.read_bytes(),str(path),'exec'),ns)
    a=ns['authority']();prior=a.load(a.PRIOR,a.PRIOR_SHA)
    artifact=prior.ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1PARENTCPU1'
    req=dict(artifact_root=str(artifact),gpu_uuids=[ns['GPU_UUID']],physical_gpu_indices=[0],ports=[9013],
        cpu_threads=8,host_ram_peak_gib_estimate=64,host_ram_reserve_gib=0,docker_slots=0,disk_free_min_gib=50,
        disk_output_quota_gib=16,per_gpu_peak_vram_gib_estimate=27.85,per_gpu_reserve_gib=2,
        timeout_seconds=4500,timeout_stop_seconds=90)
    manifest=dict(id=artifact.name,unit='grpo-lab-'+artifact.name.lower()+'.service',resource_request=req,
        command=['/usr/bin/env','--chdir='+str(prior.ROOT),str(prior.ROOT/'benchmarks/.venv/bin/python'),
            str(prior.HERE/'grpo31-private-actor-megakernel-startup-resume-20261011-worker-v1.py'),'--worker','--manifest',str(artifact/'manifest.json')])
    raw=json.dumps(manifest);allowed=[manifest['command'][2:]]
    class RAMPath(PurePosixPath):
        def read_text(self):return store[str(self)]
        def read_bytes(self):return self.read_text().encode()
        def write_text(self,value):store[str(self)]=value
        def mkdir(self,**kw):pass
        def open(self,*args):return contextlib.nullcontext(SimpleNamespace())
    unit=manifest['unit'];invocation='a'*32
    gates=[];negatives=0
    def fixture(mode='success'):
        nonlocal store
        m=ModuleType('_ram_original_lease');m.__file__=str(ns['LEASE']);exec(compile(ns['lease_tree'](),str(ns['LEASE']),'exec'),m.__dict__)
        store={str(m.STATE):json.dumps(dict(leases=[],active_lab_jobs=[],stage='source_control')),str(artifact/'manifest.json'):raw}
        m.Path=RAMPath;m.STATE=RAMPath(m.STATE);m.LOCK=RAMPath(m.LOCK);m.LAB=RAMPath(m.LAB)
        m.print=lambda *args,**kwargs:None
        store['/proc/meminfo']='MemTotal: 268435456 kB\n'
        m.fcntl=SimpleNamespace(LOCK_EX=1,flock=lambda *args:None)
        m.os=SimpleNamespace(cpu_count=lambda:48,replace=lambda src,dst:store.__setitem__(str(dst),store.pop(str(src))))
        m.shutil=SimpleNamespace(disk_usage=lambda _:SimpleNamespace(free=(63 if mode=='disk' else 200)*2**30))
        phase={'active':False,'launches':0}
        m.unit_state=lambda target:('active','420') if phase['active'] or target=='foreign.service' else ('inactive','0')
        def call(argv):
            if '--query-compute-apps=gpu_uuid,pid' in argv:return ns['GPU_UUID']+', 999' if mode=='compute' else ''
            if argv==['ss','-ltnH']:return 'x x x 127.0.0.1:9013' if mode=='port' else ''
            if '--query-gpu=memory.free' in argv:return '20000' if mode=='VRAM' else '32768'
            raise AssertionError(('Unexpected native metadata call',argv))
        m.call=call
        m.snapshot_code=lambda p,b,c,out: {'declared_source_fixture':hashlib.sha256(b).hexdigest()}
        m.systemd_command=lambda passed:a.owned_startup_command(passed,list(range(8)))
        def launch(argv,**kw):
            assert kw==dict(text=True,capture_output=True,check=False,timeout=15)
            state=json.loads(store[str(m.STATE)]);assert len(state['leases'])==len(state['active_lab_jobs'])==1
            assert state['leases'][0]['startup_reserved_or_unresolved'] is True and state['leases'][0]['timeout_seconds']==300
            assert argv==a.owned_startup_command(manifest,list(range(8)))
            phase['launches']+=1
            if mode=='ambiguous':raise subprocess.TimeoutExpired(argv,15)
            phase['active']=True;return SimpleNamespace(returncode=0,stdout='',stderr='Running as unit: '+unit+'; invocation ID: '+invocation)
        m.subprocess=SimpleNamespace(run=launch)
        if mode in ('GPUlease','CPU','RAM'):
            foreign=dict(id='foreign',unit='foreign.service',gpu_uuids=[ns['GPU_UUID']] if mode=='GPUlease' else [],ports=[],
                cpu_threads=45 if mode=='CPU' else 1,host_ram_peak_gib_estimate=200 if mode=='RAM' else 1,
                host_ram_reserve_gib=0,docker_slots=0)
            store[str(m.STATE)]=json.dumps(dict(leases=[foreign],active_lab_jobs=[foreign]))
        return m,phase
    store={};m,phase=fixture();m.launch(RAMPath(artifact/'manifest.json'))
    state=json.loads(store[str(m.STATE)]);assert len(state['leases'])==1 and state['leases'][0]['main_pid_at_launch']=='420'
    assert state['leases'][0]['startup_reserved_or_unresolved'] and manifest['resource_request']['timeout_seconds']==4500
    gates.append('Actual original lease checks acquire GPU0/port/CPU/RAM/disk; durable reservation precedes literal300s launch; success reconciles one row')
    for mode in ('GPUlease','CPU','RAM','compute','port','disk','VRAM'):
        m,phase=fixture(mode)
        try:m.launch(RAMPath(artifact/'manifest.json'))
        except RuntimeError:assert phase['launches']==0;negatives+=1
        else:raise AssertionError(mode)
    m,phase=fixture('ambiguous')
    try:m.launch(RAMPath(artifact/'manifest.json'))
    except subprocess.TimeoutExpired:pass
    else:raise AssertionError('Ambiguous launch')
    state=json.loads(store[str(m.STATE)]);assert state['leases'][0]['startup_reserved_or_unresolved'] and len(state['active_lab_jobs'])==1
    gates.append('Ambiguous launch retains durable unresolved lease and never signals unknown process')
    m,phase=fixture();m.launch(RAMPath(artifact/'manifest.json'));own=ns['ownership']()
    class Ops:
        def __init__(self):self.active=True;self.pid=420;self.inv=invocation;self.members={420,456};self.signals=[]
        def show(self,u):assert u==unit;return dict(ActiveState='active' if self.active else 'inactive',MainPID=str(self.pid) if self.active else '0',InvocationID=self.inv,ControlGroup='/user.slice/'+unit)
        def cmdline(self,p):return allowed[0]
        def start_ticks(self,p):return 99 if self.active else None
        def cgroup_pids(self,c):return self.members
        def terminate_exact_pid(self,p,t):assert (p,t)==(420,99);self.signals.append((p,t));self.active=False;self.members=set()
    ops=Ops();owner=own.identity(ops,unit,allowed,invocation=invocation);owner['allowed_cmdlines']=allowed
    writes=[];own.create=lambda p,r:writes.append((str(p),r))
    cleanup=ns['cleanup_function'](m,own,ops);cleanup(owner,RAMPath(artifact))
    state=json.loads(store[str(m.STATE)]);assert ops.signals==[(420,99)] and state['active_lab_jobs']==[]
    assert state['leases'][0]['state_at_launch']=='ended' and state['leases'][0]['startup_reserved_or_unresolved'] is False
    gates.append('Actual original identity/stop_owned/terminal_owned then locked reconciliation; exact PID alone signaled')
    for mutation in ('invocation','PID','members'):
        m,phase=fixture();m.launch(RAMPath(artifact/'manifest.json'));ops=Ops()
        if mutation=='invocation':ops.inv='b'*32
        if mutation=='PID':ops.pid=421
        if mutation=='members':ops.active=False;ops.members={456}
        try:ns['cleanup_function'](m,own,ops)(owner,RAMPath(artifact))
        except RuntimeError:pass
        else:raise AssertionError(mutation)
        assert not ops.signals and json.loads(store[str(m.STATE)])['active_lab_jobs'];negatives+=1
    gates.append('Foreign invocation/PID and unresolved terminal members retain lease and are never signaled')
    prep=dict(future_root_resource_limits=dict(parent_wall_seconds=425,child_RuntimeMaxSec=300,cleanup_TimeoutStopSec=90),root_current_boot_authority_review=dict(path='/review',bytes=1,sha256='1'*64),native_library_hash=dict(path='/native',bytes=1,sha256='2'*64))
    pref=dict(path='/prep',bytes=1,sha256='3'*64)
    plan=dict(schema='grpo31_private_startup_parent_root_admission_v1',root_authorized_once=True,source_review_passed=True,parent_preparation=pref,resource_limits=prep['future_root_resource_limits'],child_CPU_affinity=list(range(8)),parent_CPU_affinity=45,exclusive_GPU0_queue_reservation_held_until_terminal=True,
        independent_parent_review=dict(path='/ind',bytes=1,sha256='4'*64),startup_admission=dict(path='/spec',bytes=1,sha256='5'*64),sealed_manifest=dict(path='/manifest',bytes=1,sha256='6'*64),lease_and_availability_authority=dict(path='/lease',bytes=1,sha256='7'*64),root_current_boot_authority_review=prep['root_current_boot_authority_review'],native_library_hash=prep['native_library_hash'])
    ns['permit_gate'](plan,prep,pref)
    for key in tuple(plan):
        bad=copy.deepcopy(plan);bad.pop(key)
        try:ns['permit_gate'](bad,prep,pref)
        except (ValueError,KeyError):negatives+=1
        else:raise AssertionError('Missing permit '+key)
    gates.append('Upfront exact root permit/provider/resource/disjointCPU/exclusivequeue guards')
    ops=Ops();owner=own.identity(ops,unit,allowed,invocation=invocation)
    manifest['actor_argv']=['/native/vllm','serve','/exact/model']
    manifest['private_actor_startup']=dict(admission=plan['startup_admission'])
    native=dict(path='/native/library',stat=[66307,1,78014032,2],sha256='8'*64)
    provenance=dict(source='exact pinned startup transform')
    projection=lambda name,N,K:dict(name=name,N=N,K=K,**{key:dict(device_type='cuda',device_index=0) for key in ('prepared_q','prepared_scales','reusable_workspace')})
    row=dict(schema='grpo31_resident_decode_actual_startup_metadata_v1',pid=456,start_ticks=99,invocation_id=invocation,boot_id=ns['BOOT'],cgroup='0::'+owner['control_group']+'\n',declared_CUDA_VISIBLE_DEVICES='0',policy_version='base',selected_layer=5,
        native_library=dict(path=native['path'],stat=native['stat'],root_digest=native['sha256'],mappings=[dict(permissions='r-xp')]),
        first_actual_M1_input_or_output_captured=False,serving_M1_calibration_eligible=False,
        projections=[projection('gate_up_proj',43008,5376),projection('down_proj',5376,21504)],
        private_startup_binding=dict(manifest_path=str(artifact/'manifest.json'),manifest_sha256='9'*64,admission=plan['startup_admission'],original_actor_argv=manifest['actor_argv'],source_transform=provenance))
    def check(candidate,apps=None):ns['witness_gate'](candidate,owner,manifest,native,ops,apps if apps is not None else ns['GPU_UUID']+', 456','9'*64,provenance)
    check(row)
    mutations=[('boot',lambda r:r.update(boot_id='old')),('pid',lambda r:r.update(pid=999)),('invocation',lambda r:r.update(invocation_id='b'*32)),
        ('cgroup',lambda r:r.update(cgroup='0::/foreign')),('visible',lambda r:r.update(declared_CUDA_VISIBLE_DEVICES='6')),
        ('source',lambda r:r['private_startup_binding'].update(source_transform={})),('manifest',lambda r:r['private_startup_binding'].update(manifest_sha256='0'*64)),
        ('library',lambda r:r['native_library'].update(root_digest='0'*64)),('shape',lambda r:r['projections'][0].update(N=1)),
        ('M1',lambda r:r.update(serving_M1_calibration_eligible=True))]
    for name,change in mutations:
        bad=copy.deepcopy(row);change(bad)
        try:check(bad)
        except ValueError:negatives+=1
        else:raise AssertionError(name)
    for apps in ('GPU-foreign, 456',ns['GPU_UUID']+', 999',ns['GPU_UUID']+', 456\nGPU-foreign, 456'):
        try:check(row,apps)
        except ValueError:negatives+=1
        else:raise AssertionError('Wrong actual GPU/PID join')
    gates.append('Actual witness validator joins exact child PID/start/invocation/cgroup/currentboot/source/native geometry to GPU0 UUID; M1 readiness remains false')
    saved=sys.argv;sys.argv=[str(path)]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:ns['main']()
        assert json.loads(out.getvalue())['GPU_service_queue_actions']==0
    finally:sys.argv=saved
    gates.append('Physical-equivalent default-off main makes no actor, authority, model or service action')
    record=dict(schema='grpo31_private_startup_parent_RAM_source_proof_v1',passed=True,gates=gates,negative_controls=negatives,
        fixture_scope='Exact source-derived lease launch and original identity/stop/terminal/cleanup bodies; strict RAM Path/native metadata/subprocess/snapshot-code collaborators. Model-header preflight is not executed. GPU queries are RAM strings, archive snapshot is not executed.',
        actual_model_header_library_tensor_trace_archive_bytes=0,framework_imports=0,GPU_service_queue_calls=0,actual_startup_eligible=False,
        resource=dict(CPU_affinity=[45],math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    (HERE/(PREFIX+'proof-v1.json')).write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))


if __name__=='__main__':main()
