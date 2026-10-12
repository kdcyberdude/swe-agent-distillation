"""Default-off source/temporary-metadata proof; no live GPU/queue/DSO actions."""
import argparse
import ast
import copy
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import FunctionType, SimpleNamespace

HERE=Path(__file__).resolve().parent
UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
PREFIX='baseline32k-current-pm20-GPU0-preflight'
WORKER=HERE/(PREFIX+'-worker-v1.py')
CONTROLLER=HERE/(PREFIX+'-controller-v1.py')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def derivative(text,kind):
    text=text.replace('GPU2','GPU0').replace('gpu2','gpu0')
    edits=[("queued['gpus'] == [2]","queued['gpus'] == [0]")]
    if kind=='worker':
        edits=[('GPU-ef79a5da-b848-4f9d-0757-fef2c475b445',UUID),
            ("'dram__bytes_read.sum'","'dram__bytes_op_read.sum'"),
            ("'dram__bytes_write.sum'","'dram__bytes_op_write.sum'"),("'ad102'","'gb202'"),
            ('gpus={2:dict','gpus={0:dict'),("queued['gpus']==[2]","queued['gpus']==[0]"),
            ('GPU_indices=[2]','GPU_indices=[0]'),("before['gpus'][2]","before['gpus'][0]"),
            ('base.owner_gate(before,2,','base.owner_gate(before,0,'),('physical_GPU=2','physical_GPU=0'),
            ("'--collect','gb202','2'","'--collect','gb202','0'"),
            ('base.owner_gate(snapshot,2,','base.owner_gate(snapshot,0,'),
            ("target['physical_index']==2","target['physical_index']==0"),
            ('base.owner_gate(after,2,','base.owner_gate(after,0,'),('physical_GPU":2','physical_GPU":0')]
    for before,after in edits:
        assert text.count(before)==(2 if before=="'ad102'" else 1),(kind,before)
        text=text.replace(before,after)
    return text

def prove():
    began=time.monotonic();checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    def rejected(name,call):
        try:call()
        except AssertionError:checks.append(name)
        else:raise AssertionError('Missing rejection '+name)
    old=HERE/'baseline32k-current-pm20-GPU2-preflight-worker-v1.py'
    oldcontroller=HERE/'baseline32k-current-pm20-GPU2-preflight-controller-v1.py'
    check('immutable_passed_GPU2_worker',sha(old)=='0d28981b6dffb004ab340733fee30c24fb2ba7cfc391358dce0a253d41bfc692')
    check('immutable_passed_GPU2_controller',sha(oldcontroller)=='2a2bd32600504213170373d04fd64e6d65613e4c6f7f28b0ec5187b2522d7f08')
    check('whole_worker_identity_architecture_inverse',WORKER.read_text()==derivative(old.read_text(),'worker'))
    check('whole_controller_identity_inverse',CONTROLLER.read_text()==derivative(oldcontroller.read_text(),'controller'))
    spec=importlib.util.spec_from_file_location('private_CPU_GPU0_preflight',WORKER)
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    for name in ('sha','stat_identity','held_fd','process_start','stop_owned'):
        def node(path):
            return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
        check('unchanged_'+name,ast.dump(node(old),include_attributes=False)==ast.dump(node(WORKER),include_attributes=False))
    check('unchanged_binary_METRIC5_period_budget',worker.BINARY_SHA=='2744ff5cfaa566fd630d484700bbfabb6fadf746e7674ff4da4e72992801fcfd'
        and len(worker.METRICS)==5 and worker.MAX_METADATA==64*2**20)
    check('source_exact_GB202_METRIC5',worker.METRICS==['dram__bytes_op_read.sum','dram__bytes_op_write.sum','dram__bytes.sum','pcie__read_bytes.sum','pcie__write_bytes.sum'])
    cpp=HERE/'baseline32k-pm20-collector-v1.cpp'
    check('binary_source_GB202_mapping_preserved','"dram__bytes_op_read.sum", "dram__bytes_op_write.sum", "dram__bytes.sum", "pcie__read_bytes.sum", "pcie__write_bytes.sum"' in cpp.read_text())
    default_off={}
    for path in (WORKER,CONTROLLER):
        p=subprocess.run([sys.executable,'-B',str(path)],capture_output=True,text=True,timeout=5)
        check('actual_default_off_'+path.name,p.returncode==0 and json.loads(p.stdout)['default_off'] is True)
        default_off[path.name]=p.stdout.strip()
    with tempfile.TemporaryDirectory(prefix='GPU0-preflight-CPUproof-') as temp:
        base=Path(temp);lab=base/'lab';(lab/'gpu-leases').mkdir(parents=True)
        lock=lab/'lease.lock';gpu=lab/'gpu-leases'/(UUID+'.lock');lock.touch();gpu.touch()
        with lock.open() as global_fd,gpu.open() as gpu_fd:
            fcntl.flock(global_fd,fcntl.LOCK_SH|fcntl.LOCK_NB);fcntl.flock(gpu_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            ns=dict(vars(worker),LAB=lab)
            ingress=FunctionType(worker.inherited_gpu0_fds.__code__,ns)
            held=ingress();check('actual_two_private_OFDs_GPU0_identity',set(held)=={str(lock),str(gpu)}
                and held[str(lock)]['mode']=='READ' and held[str(gpu)]['mode']=='WRITE')
            rejected('wrong_OFD_mode',lambda:worker.held_fd(global_fd.fileno(),lock,'WRITE'))
            rejected('wrong_OFD_inode',lambda:worker.held_fd(global_fd.fileno(),gpu,'READ'))
            with lock.open() as unheld:
                rejected('unheld_FD_cannot_borrow_other_READ_owner',lambda:worker.held_fd(unheld.fileno(),lock,'READ'))
            fcntl.flock(gpu_fd,fcntl.LOCK_UN)
            rejected('missing_GPU0_reservation',ingress)
            fcntl.flock(gpu_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        job=base/'private-job';job.mkdir();output=job/'worker';ap=base/'private-admission.json'
        admission=dict(queue_label=job.name,worker_sha256=sha(WORKER),source_sha256={str(WORKER):sha(WORKER)})
        ap.write_text(json.dumps(admission))
        queued=dict(gpus=[0],kind='diagnostic',cpu_threads=2,timeout_seconds=90,max_ram_gib=2,
                    source_sha256={str(WORKER):sha(WORKER),str(ap):sha(ap)})
        def write(q,change=None):
            (job/'job.json').write_text(json.dumps(q))
            launch=dict(pid=314159,job_sha256=sha(job/'job.json'),uuids=[UUID],boot_id=worker.BOOT,
                        source_sha256=q['source_sha256'],cores=[0,1])
            if change:launch.update(change)
            (job/'launch.json').write_text(json.dumps(launch))
        ns=dict(vars(worker),os=SimpleNamespace(getpid=lambda:314159,sched_getaffinity=lambda _: {0,1}))
        gate=FunctionType(worker.queue_gate.__code__,ns)
        write(queued);accepted=gate(output,admission,ap)
        check('actual_worker_queue_gate_GPU0_positive',accepted['GPU_indices']==[0] and accepted['UUIDs']==[UUID])
        for name,key,value in [('wrong_GPU','gpus',[2]),('wrong_kind','kind','performance'),('wrong_timeout','timeout_seconds',91),
                               ('wrong_CPU_count','cpu_threads',3),('wrong_RAM','max_ram_gib',3)]:
            bad=copy.deepcopy(queued);bad[key]=value;write(bad);rejected(name,lambda:gate(output,admission,ap))
        for name,change in [('wrong_PID',{'pid':314160}),('wrong_job_hash',{'job_sha256':'0'*64}),
                            ('wrong_UUID',{'uuids':['GPU-wrong']}),('wrong_boot',{'boot_id':'wrong'})]:
            write(queued,change);rejected(name,lambda:gate(output,admission,ap))
        bad=copy.deepcopy(queued);bad['source_sha256'][str(ap)]='0'*64;write(bad)
        rejected('wrong_admission_source_join',lambda:gate(output,admission,ap))
    oldprep=HERE/'baseline32k-current-pm20-GPU2-preflight-PREP-v1.json'
    inherited=json.loads(oldprep.read_text());readout=HERE/'baseline32k-current-pm20-GPU2-preflight-actual-readout-v1.json'
    check('historical_GPU2_actual_PASS_not_repeated',json.loads(readout.read_text())['passed'] is True)
    paths=set(map(Path,inherited['source_sha256']))|{old,oldcontroller,oldprep,readout,WORKER,CONTROLLER,Path(__file__).resolve(),
        HERE/'baseline32k-current-pm20-GPU2-preflight-controller-CPUproof-v1.json',HERE/'baseline32k-new-output-NVMe-resource-v1.json'}
    pins={str(p):sha(p) for p in sorted(paths)}
    proof=dict(schema='baseline32k_current_pm20_GPU0_preflight_CPUproof_v1',passed=True,checks=checks,check_count=len(checks),
        source_sha256=pins,default_off_stdout=default_off,whole_source_inverse=True,private_temp_OFDs_and_metadata_only=True,
        live_lab_GPU_DSO_framework_Docker_AP_queue_network_Git_calls=0,elapsed_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        scope='Source/identity/OFD/queue-metadata proof only. No GB202 metric availability or actual driver/clock/counter/cleanup qualification.',
        allowed_delta='Only GPU identity/UUID/index/functions/schema/root flag/directory/controller worker route; chip and source-required GB202 read/write metric spellings. No binary, periods, numerical2 power/budget constants, owner gates/readers/clock/final/cleanup changes.')
    proof_path=HERE/(PREFIX+'-CPUproof-v1.json');assert not proof_path.exists()
    proof_path.write_text(json.dumps(proof,indent=2)+'\n')
    pins[str(proof_path)]=sha(proof_path)
    prep=dict(schema='baseline32k_current_pm20_GPU0_preflight_PREP_v1',default_off=True,dispatch_allowed=False,
        status='SOURCE_CPU_PROVED_ROOT_FRESH_ADMISSION_HELD',source_sha256=pins,
        worker=dict(path=str(WORKER),sha256=sha(WORKER),bytes=WORKER.stat().st_size),
        controller=dict(path=str(CONTROLLER),sha256=sha(CONTROLLER),bytes=CONTROLLER.stat().st_size),
        CPUproof=dict(path=str(proof_path),sha256=sha(proof_path),bytes=proof_path.stat().st_size),
        derived_unchanged_GPU2_PREP=dict(path=str(oldprep),sha256=sha(oldprep)),
        decision='Earn current-boot GPU0/GB202 passive20ms fivecounter readiness only; prior successful AD102 probe reused without rerun.',
        physical_GPU_indices=[0],GPU_UUIDs=[UUID],GPU6_excluded=True,other_GPU_indices_never_targeted=[1,2,3,4,5,6],
        collector_contract={**inherited['collector_contract'], 'chip':'gb202','metrics':worker.METRICS,
            'owner_rule':'Same initial selectedGPU0 graphics-only allowance plus owned collector; active_lab_jobs=[] remains required.',
            'inherited_lease_rule':'One inherited globalREAD and selectedGPU0 WRITE OFD; exact held_fd source unchanged; no live-lock acquisition.'},
        collector_binary=inherited['collector_binary'],library_fingerprints=inherited['library_fingerprints'],
        runtime=dict(worker_max_seconds=60,queue_timeout_seconds=90,cpu_threads=2,max_ram_gib=2,
            metadata_max_MiB=64,binary_images_max_MiB=512,per_file_RLIMIT_bytes=512*2**20,
            root_only_flag='BASELINE32K_CURRENT_PM20_GPU0_ROOT_ALLOWED',CUDA_VISIBLE_DEVICES=UUID,
            command_template=['ROOT_QUEUE_TWO_CORES_PYTHON',str(CONTROLLER),'--run','--output','ROOT_NEW_QUEUE_WORKER_PATH','--admission','ROOT_NEW_GPU0_AP_JSON'],
            body_alarm_scope='Cold source/storage ingress and5slaunch wait inside90s queue; worker.run body60s alarm, cleanup original TERM2/KILL3 plus owners-after.'),
        root_required_admission=dict(schema='baseline32k_current_pm20_GPU0_admission_v1',queue_label='ROOT_FRESH_GPU0_LABEL',
            worker_sha256=sha(WORKER),controller_sha256=sha(CONTROLLER),binary_sha256=worker.BINARY_SHA,
            boot_id=worker.BOOT,loaded_driver_sha256='ROOT_FRESH_READ',library_fingerprints='ROOT_FRESH_4_REALPATH_STAT_SHA',
            required_booleans=['root_authorized_once','source_review_passed']),
        held_runtime_gates=['Root fresh source/binary/interpreter/4DSO hash and currentboot/driver/stat identities.',
            'Fresh GPU0 owners/headroom/inherited two queue OFDs and exact2CPUs; direct owned controller sets ROOTflag only after AP/queuePID joins.',
            'Actual GB202 metric5 availability/onepass/20ms online-final/clock/allanchor/stoppedimage/loadedDSO/setupmemory/ownedcleanup are outcomes.',
            'Root queue source map includes GPU canonical UUID helper benchmarks/gpu_setup/run.py and unchanged collector binary as needed. No job.environment ROOTflag assumption.'],
        qualification=dict(actual_GB202_readiness_qualified=False,all6_readiness_qualified=False,MFU=None,training_DRAM_bandwidth=None,PCIe_wire_bytes=None),
        preparation=dict(CPU=45,max_RAM_GiB=2,GPU_DSO_framework_model_Docker_queue_AP_Git_network_calls=0))
    prep_path=HERE/(PREFIX+'-PREP-v1.json');assert not prep_path.exists();prep_path.write_text(json.dumps(prep,indent=2)+'\n')
    print(json.dumps(dict(passed=True,checks=len(checks),proof_path=str(proof_path),proof_sha256=sha(proof_path),
        PREP_path=str(prep_path),PREP_sha256=sha(prep_path),worker_sha256=sha(WORKER),controller_sha256=sha(CONTROLLER),
        elapsed_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prove',action='store_true');args=parser.parse_args()
    if args.prove:prove()
    else:print('{"default_off":true,"GPU_framework_DSO_Docker_AP_queue_calls":0}')
