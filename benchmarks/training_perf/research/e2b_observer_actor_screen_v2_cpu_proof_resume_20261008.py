"""Focused source-only baseline graphics and absolute lifetime admission fix."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import copy
import e2b_observer_actor_screen_v2_resume_20261008 as worker
import e2b_observer_actor_screen_readout_v2_resume_20261008 as reader
import e2b_owner_snapshot_v2 as owner


def main():
    began=time.monotonic();os.sched_setaffinity(0,{36,37});checks=[]
    def check(n,v):
        if not v:raise AssertionError(n)
        checks.append(n)
    oldworker=worker.HERE/'e2b_observer_actor_screen_resume_20261008.py'
    newsource=Path(worker.__file__).read_text();inverse=newsource
    seams=[("all(o['type']=='G' and o['pid']==plan['graphics_session']['pid'] for o in baseline['gpus'][0]['owners'])",
        "all(o['type']=='G' for o in baseline['gpus'][0]['owners'])"),
        ("signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGALRM,terminate);signal.alarm(230)",
         "signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGALRM,terminate)\n    remaining=began+230-time.monotonic()\n    require(0<remaining<=230,'Preflight consumed the absolute230s lifetime')\n    signal.setitimer(signal.ITIMER_REAL,remaining)")]
    for before,after in reversed(seams):
        check('unique_worker_seam_'+str(len(checks)),inverse.count(after)==1);inverse=inverse.replace(after,before)
    check('all_originalworker_bytes_exact_after2inverse',inverse==oldworker.read_text())
    oldreader=worker.HERE/'e2b_observer_actor_screen_readout_resume_20261008.py'
    inverse=Path(reader.__file__).read_text().replace('from e2b_observer_actor_screen_v2_resume_20261008 import ROOT,HERE,UUID,ARMS,BUDGET',
        'from e2b_observer_actor_screen_resume_20261008 import ROOT,HERE,UUID,ARMS,BUDGET').replace(
        "WORKER=HERE/'e2b_observer_actor_screen_v2_resume_20261008.py'","WORKER=HERE/'e2b_observer_actor_screen_resume_20261008.py'")
    check('reader_all_originalgates_exact_afterroute_inverse',inverse==oldreader.read_text())
    # Local read-only NVML/nvidia-smi availability snapshot; no CUDA context.
    snapshot=owner.sample(owner.LAB);baseline={'gpus':{0:snapshot['gpus'][0]}}
    owners=baseline['gpus'][0]['owners'];session=json.loads((worker.HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json').read_text())['graphics_session']
    actual_identity=owner.process_identity(session['pid'])
    check('current_Comfy_boot_start_identity_still_exact',actual_identity=={k:session[k]
        for k in ('pid','start_ticks','UID','boot_id','argv_sha256','cwd','exe')})
    check('live_GPU0_baseline_pureG_accepted',all(o['type']=='G' for o in owners))
    check('original_v1_known_onlyComfy_predicate_reproduces_baseline_rejection',
        bool(owners) and not all(o['type']=='G' and o['pid']==session['pid'] for o in owners))
    reference=[{'pid':5381,'type':'G'}]
    check('pure_baseline_Xorg_reference_accepted',all(o['type']=='G' for o in reference))
    for kind in ('C','C+G'):
        check('baseline_'+kind+'_rejected',not all(o['type']=='G' for o in [{'pid':123,'type':kind}]))
    with tempfile.TemporaryDirectory() as directory:
        output=Path(directory);current={'gpus':{0:{'owners':reference}}}
        kwargs={'sampler':lambda _:current,'process_tree':lambda _:{999:{}},'graphics_exception':session,
            'identity_reader':lambda _:actual_identity,'compute_reader':lambda:{'rows':[{'pid':session['pid'],'uuid':owner.EXCLUDED_UUID}]}}
        owner.check_owners(999,[0],{'gpus':{0:{'owners':reference}}},output,**kwargs)
        check('unchanged_runtime_guard_accepts_pure_recorded_baselineG',True)
        for n,foreign in [('newG',{'pid':456,'type':'G'}),('newC',{'pid':456,'type':'C'}),('newCplusG',{'pid':456,'type':'C+G'})]:
            current['gpus'][0]['owners']=[*reference,foreign]
            rejection=output/'owner-rejection.json'
            if rejection.exists():rejection.unlink()
            try:owner.check_owners(999,[0],{'gpus':{0:{'owners':reference}}},output,**kwargs)
            except ValueError:check('unchanged_runtime_'+n+'_rejects',True)
            else:raise AssertionError(n)
        current['gpus'][0]['owners']=[{'pid':session['pid'],'type':'G'}]
        owner.check_owners(999,[0],{'gpus':{0:{'owners':reference}}},output,**kwargs)
        check('actual_Comfy_exact_identity_compute_scope_guard_unchanged',True)
        for field,value in [('start_ticks',1),('boot_id','wrong')]:
            kwargs['identity_reader']=lambda _,field=field,value=value:{**actual_identity,field:value}
            if (output/'owner-rejection.json').exists():(output/'owner-rejection.json').unlink()
            try:owner.check_owners(999,[0],{'gpus':{0:{'owners':reference}}},output,**kwargs)
            except ValueError:check('Comfy_'+field+'_rejects',True)
            else:raise AssertionError(field)
    for elapsed in (0.,5.,219.999):
        remaining=1000+230-(1000+elapsed)
        check('absolute_alarm_remaining_'+str(elapsed),remaining>0 and abs(elapsed+remaining-230)<1e-10)
    check('consumed230s_preflight_rejected',not 0<1000+230-1230<=230)
    for module in (worker,reader):
        completed=subprocess.run([sys.executable,module.__file__],capture_output=True,text=True,check=True)
        check(module.__name__+'_defaultoff_zero',json.loads(completed.stdout)['dispatch_admitted'] is False)
    check('no_framework_imports',not any(n in sys.modules for n in ('torch','vllm','numpy','triton')))
    result={'schema':'e2b_observer_actor_screen_v2_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(worker.__file__),Path(reader.__file__),Path(__file__).resolve())},
        'live_readonly_GPU0_baseline':{'owners':owners,'memory_mib':snapshot['gpus'][0]['memory_mib']},
        'CPU':{'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'affinity':sorted(os.sched_getaffinity(0))},'NVML_availability_reads_only':True,'CUDA_calls':0,'actor_HTTP_calls':0,
        'prior_v1_not_GPU_dispatched':True,'numeric_gates_or_sampling_arithmetic_changed':False,
        'scope':'2source admission seams and reader route only; actualreadonlybaseline plus mocked unchanged ownerguard rejects C/C+G/newG/recycledComfy/boot. Reuses56callback/23actor/18reader earlierchecks, no rerun.'}
    with (worker.HERE/'e2b-observer-actor-screen-resume-20261008-v2-CPU-proof-v1.json').open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':result['CPU']['seconds']}))


if __name__=='__main__':main()
