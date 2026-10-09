"""Prospective held-packet admission proof; no new job or GPU result is invented."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import tempfile
import time

import e2b_sft_av_cache_profile_resume_20261008 as worker
import e2b_sft_av_cache_profile_readout_resume_20261008 as reader


def main():
    os.sched_setaffinity(0, {45})
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('110s packet proof bound')))
    signal.setitimer(signal.ITIMER_REAL,110)
    began=time.monotonic(); checks=[]
    def passed(label,value): assert value,label; checks.append(label)
    def rejects(label, operation):
        try: operation()
        except ValueError: checks.append(label); return
        raise AssertionError('Accepted changed contract: '+label)
    h=worker.HERE
    gpu=worker.profile.read(worker.PREP)
    cpu=worker.profile.read(h/'e2b-sft-av-cache-profile-readout-resume-20261008-preparation-v1.json')
    manifest=worker.profile.read(h/'e2b-sft-av-cache-profile-resume-20261008-manifest-preparation-v1.json')
    original_admit=reader.prior.admit
    prior=reader.prepared()
    for path,digest in cpu['source_sha256'].items(): passed('current prepared source '+Path(path).name, prior.sha(path)==digest)
    passed('GPU and CPU remain held with no admitted operation', gpu['default_off'] is True and gpu['dispatch_admitted'] is False and cpu['default_off'] is True and cpu['dispatch_admitted'] is False and cpu['operation'] is None and manifest['dispatch_allowed'] is False)
    passed('manifest source closure is original sources plus exact prepared GPU packet', manifest['source_sha256']=={**gpu['source_sha256'],str(worker.PREP):prior.sha(worker.PREP)})
    passed('original queue and reader CPU limits retained', gpu['resources']['cpu_threads']==26 and gpu['resources']['worker_threads']==4 and gpu['resources']['max_ram_gib']==208 and gpu['resources']['timeout_seconds']==180 and gpu['profile_budget']['worker_timeout_seconds']==170 and cpu['resources']==dict(CPU_threads=1,RAM_GiB=2,worker_seconds=110,external_seconds=120))
    reference=prior.read(gpu['first2rows_reference']['path'])
    passed('actual qualified selected AV48 reference has all294 rows and 48 measured updates', len(reference['per_rank'])==6 and all(len(r['rows'])==49 for r in reference['per_rank']) and len(reference['aggregate'])==48 and prior.sha(gpu['first2rows_reference']['path'])==gpu['first2rows_reference']['sha256'])
    passed('actual active rank reference has AV1715 records; new diagnostic admits only70', all(len(reference['per_rank'][r]['checkpoint_cache']['attention_av_cache']['records'])==1715 for r in (0,1,5)) and gpu['cache_configuration']['AV_records']==70)
    passed('held command routes to new facade/new plan with original full6 torchrun', manifest['command']==[str(worker.profile.ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(Path(worker.__file__).resolve()),'--run','--plan',str(worker.ADMITTED),'--output','{output}'])
    with tempfile.TemporaryDirectory(prefix='av-profile-prospective-admission-') as directory:
        review=Path(directory)/'synthetic-source-review.json'; review.write_text('{"synthetic_CPU_admission_fixture":true}\n')
        review_pin=dict(path=str(review),sha256=prior.sha(review))
        prospective_gpu={**copy.deepcopy(gpu),'default_off':False,'dispatch_admitted':True,'hold_reason':None,'root_source_admission':review_pin}
        prospective_gpu['source_sha256'][str(review)]=review_pin['sha256']
        prospective_manifest={**copy.deepcopy(manifest),'dispatch_allowed':True}
        binding=dict(preparation=dict(path=str(worker.PREP),sha256=prior.sha(worker.PREP)), admitted_plan=dict(path=str(worker.ADMITTED),sha256=''),manifest=dict(path=str(prior.MANIFEST),sha256=''),job=str(prior.JOB))
        prospective_cpu={**copy.deepcopy(cpu),'default_off':False,'dispatch_admitted':True,'root_source_admission':review_pin,'operation':binding}
        prospective_cpu['source_sha256'][str(review)]=review_pin['sha256']
        mappings={str(worker.ADMITTED):prospective_gpu,str(prior.MANIFEST):prospective_manifest,str(prior.CPU_ADMITTED):prospective_cpu}
        original_read,original_sha=prior.read,prior.sha
        def encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
        binding['admitted_plan']['sha256']=hashlib.sha256(encoded(prospective_gpu)).hexdigest()
        binding['manifest']['sha256']=hashlib.sha256(encoded(prospective_manifest)).hexdigest()
        class ReachedActualJobReceipts(Exception):pass
        def synthetic_read(path):
            key=str(path)
            if key==str(prior.JOB/'job.json'):raise ReachedActualJobReceipts()
            if key in mappings:return mappings[key]
            return original_read(path)
        def synthetic_sha(path):
            key=str(path)
            return hashlib.sha256(encoded(mappings[key])).hexdigest() if key in mappings else original_sha(path)
        prior.read,prior.sha=synthetic_read,synthetic_sha
        try:
            try:original_admit(prior.CPU_ADMITTED,1)
            except ReachedActualJobReceipts:checks.append('unchanged original CPU and GPU admission accepts prospective all6 packet through real future job boundary')
            else:raise AssertionError('Future actual job receipt boundary was not reached')
            for target,key,replacement in [(prospective_cpu,'resources',dict(CPU_threads=2)),(prospective_cpu,'ranks',[1]),(prospective_cpu,'one_rank_per_invocation',False),(prospective_gpu,'sft_arguments',[]),(prospective_gpu,'resources',dict(cpu_threads=1)),(prospective_gpu,'first2rows_reference',dict(path='old-reference',sha256='0'*64)),(prospective_gpu,'cache_configuration',{})]:
                saved=target[key];target[key]=replacement
                rejects('original prospective admission rejects changed '+('CPU ' if target is prospective_cpu else 'GPU ')+key,lambda:original_admit(prior.CPU_ADMITTED,1))
                target[key]=saved
            saved=binding['job'];binding['job']='old-job'
            rejects('original prospective admission rejects stale job route',lambda:original_admit(prior.CPU_ADMITTED,1));binding['job']=saved
        finally:prior.read,prior.sha=original_read,original_sha
        launch=dict(command=[s.replace('{output}',str(prior.JOB/'worker')) for s in prospective_manifest['command']],gpus=list(range(6)),uuids=gpu['uuids'],cores=list(range(26)),environment={'CUDA_VISIBLE_DEVICES':','.join(gpu['uuids'])})
        receipt=dict(command=launch['command'],label=prior.JOB.name,gpus=list(range(6)),reason='completed',exit_code=0,timed_out=False,wall_seconds=150)
        prior.launch_contract(prospective_manifest,launch,receipt,gpu)
        checks.append('source-derived launch helper accepts new entry and current job/plan globals')
        for target,key,replacement in [(prospective_manifest,'command',[*prospective_manifest['command'][:4],'old-worker',*prospective_manifest['command'][5:]]),(prospective_manifest,'gpus',[0,1]),(prospective_manifest,'diagnostic_timing',False),(receipt,'exit_code',1),(receipt,'wall_seconds',181),(launch,'cores',list(range(25)))]:
            saved=target[key];target[key]=replacement
            rejects('original launch contract rejects '+key,lambda:prior.launch_contract(prospective_manifest,launch,receipt,gpu));target[key]=saved
    result=dict(schema='e2b_selected_AV_cache_profile_packet_CPU_proof_v1',status='PASS',checks=checks,check_count=len(checks),
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0),
        packet_sha256={str(path):prior.sha(path) for path in [worker.PREP,h/'e2b-sft-av-cache-profile-readout-resume-20261008-preparation-v1.json',h/'e2b-sft-av-cache-profile-resume-20261008-manifest-preparation-v1.json',h/'e2b-sft-av-cache-profile-resume-20261008-source-contract-v1.json',Path(__file__)]},
        actual_new_job_or_GPU_artifacts_read=False,synthetic_ROOT_append_used_only_in_memory=True,
        scope='All current held source pins checked; original prospective CPU/GPU admission exercised up to deliberately intercepted future job receipt read; original launch contract exercised separately. No source archive, leases, runtime, loss or trace qualification manufactured.')
    output=h/'e2b-sft-av-cache-profile-resume-20261008-packet-CPU-proof-v1.json'
    with output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),CPU_resources=result['CPU_resources'],sha256=prior.sha(output))))


if __name__=='__main__':main()
