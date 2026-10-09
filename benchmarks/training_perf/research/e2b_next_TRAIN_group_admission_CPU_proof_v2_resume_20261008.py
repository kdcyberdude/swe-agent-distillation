"""Bounded actual prepared parent/recursive admission regression; no services or framework."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
import e2b_next_TRAIN_collector_resume_20261008 as old
import e2b_next_TRAIN_collector_v2_resume_20261008 as worker
import e2b_next_TRAIN_collector_readout_v2_resume_20261008 as reader
import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
import e2b_offpolicy_parent_v2 as basis


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run():
    began=time.monotonic();checks=[];external=[]
    def check(name,ok):assert ok,name;checks.append({'name':name,'passed':True})
    def reject(name,fn,text=None):
        try:fn()
        except (ValueError,AssertionError,KeyError) as exc:
            if text:assert text in str(exc),(name,str(exc))
            checks.append({'name':name,'passed':True,'rejected':str(exc)});return
        raise AssertionError('Accepted invalid '+name)
    prep=json.loads((HERE/'e2b-next-TRAIN-group-resume-20261008-preparation-v1.json').read_text())
    packet=copy.deepcopy(prep['packet']);route=resources.route([0,1,2,3,4])
    packet.update(source_sha256={**prep['source_sha256'],str(Path(worker.__file__)):sha(worker.__file__)},
        phase_resource_route=route,gpus=[0],server_cores=route['actor'],learner_cores=route['learner'],collector_cores=route['collector'])
    worker.task_gate(packet)
    def isolated(runtime):
        terminal=worker.admission_terminal(runtime)
        leaf=runtime.admission
        for name in ('previous','original_admission','original_admission','original','original_admission','original_admission','original_admission'):
            leaf=dict(zip(leaf.__code__.co_freevars,leaf.__closure__))[name].cell_contents
        namespace=leaf.__closure__[0].cell_contents
        tested={}
        def preflight(p,document):
            assert p['identity']==document['actor_identity'] and p['cycle_id']==document['cycle_id'] and document['rollouts']==[]
            tested.clear();tested.update(actor=p['actor'],actor_overrides=p['actor_overrides'],actor_extra_environment=p['actor_extra_environment'],
                adapter={'export':{'safetensors_file_sha256':p['identity']['adapter_sha256']},'alias':p['identity']['actor_alias']})
            external.append('external earned density/actor proof substituted; actual resource/task checks run')
            argv=[str(namespace['PYTHON']),str(namespace['ENTRY']),*p['actor']['argv'][1:],*p['actor_overrides'],
                '--lora-modules',p['identity']['actor_alias']+'='+p['initial_adapter']['directory']]
            return {'adapter_sha256':p['identity']['adapter_sha256'],'actor_recipe':{'argv':argv,'math_overrides':p['actor_overrides']},'realized_FP32_head':{'stub_external_proof':True}}
        terminal['preflight']=preflight;terminal['original_actor_packet']=lambda report:tested
        namespace['owner']=SimpleNamespace(packet_gate=lambda p:external.append('external owner packet proof'))
        namespace['head_gate']=lambda fields,sources:external.append('external earned head proof')
        return namespace
    def runner(argv,**kwargs):
        assert '--cpu-preflight' in argv and str(argv[0]).endswith('/benchmarks/agent-env/bin/python')
        assert kwargs['env']['CUDA_VISIBLE_DEVICES']=='' and kwargs['timeout']==30 and kwargs['check'] is True
        p=json.loads(kwargs['input']);assert p['task_id']==worker.TASK and p['seeds']==worker.SEEDS and p['episode_timeout_seconds']==120
        external.append('original source-bound agent-env import/config probe mocked; no subprocess')
        return SimpleNamespace(stdout='{"status":"CPU_runner_preflight_pass"}')
    original=old.prepared();isolated(original)
    with patch('subprocess.run',side_effect=runner):
        reject('original actual full recursive admission reproduces task5 failure',lambda:original.admission(packet),
               'Original GPU/CPU/TRAIN#5/task/phase bounds changed')
    runtime=worker.prepared();namespace=isolated(runtime)
    with tempfile.TemporaryDirectory() as d,patch('subprocess.run',side_effect=runner):
        parent=runtime.Parent(copy.deepcopy(packet),Path(d)/'cycle')
        check('actual prepared Parent constructs without actor/services',parent.packet==packet and parent.processes==[] and parent.role_groups=={})
        report=runtime.admission(copy.deepcopy(packet))
        check('all actual recursive task/phase/graph/observer admissions pass',report['actual_phase_resource_route']==route and report['resource_projection_is_validation_only'] is True)
        for name,key,value in [('oldtask','task_id','fastapi_14301'),('quarantinedtask','task_id','rich_3882'),
            ('foreignactorcore','server_cores',[9,10]),('foreigncollectorcore','collector_cores',[9]),
            ('wrongGPU','gpus',[2]),('attemptlimit','episode_timeout_seconds',121),('parentlimit','parent_timeout_seconds',1201),
            ('updatelimit','update_timeout_seconds',121),('restorelimit','restore_timeout_seconds',121),('seedduplicate','seeds',[731731]*6)]:
            bad=copy.deepcopy(packet);bad[key]=value
            reject('full recursive parent '+name,lambda bad=bad:runtime.admission(bad))
        for name,key,value in [('phasepolicy','policy',{}),('phaseroute','collector',[9])]:
            bad=copy.deepcopy(packet);bad['phase_resource_route'][key]=value
            reject('full recursive parent '+name,lambda bad=bad:runtime.admission(bad))
        bad=copy.deepcopy(packet);bad['chat_capture_policy']={};reject('eightrequest policy preserved',lambda:runtime.admission(bad))
        bad=copy.deepcopy(packet);bad['rollout_budget']={};reject('eightstep policy preserved',lambda:runtime.admission(bad))
        bad=copy.deepcopy(packet);bad['graph_cycle_binding']={};reject('graph binding preserved',lambda:runtime.admission(bad))
        bad=copy.deepcopy(packet);bad['source_sha256'][str(worker.HERE/'e2b_offpolicy_parent_session_resume_20261008.py')]='0'*64
        reject('original source pin remains mandatory',lambda:runtime.admission(bad))
    import e2b_public_episode_worker_v2 as collector_basis
    collector=collector_basis.prepared();collector.preflight=lambda p,d:external.append('external collector density proof')
    worker.resource_task_collector(collector,packet)
    for i in range(6):collector.admission(packet,i)
    check('actual source-derived collector all six admissions pass',True)
    for name,change,attempt in [('oldtask',{'task_id':'fastapi_14301'},0),('badcore',{'collector_cores':[99]},0),
        ('attemptlimit',{'episode_timeout_seconds':121},0),('indexnegative',{},-1),('indexsix',{},6),('boolindex',{},True)]:
        reject('actual collector '+name,lambda change=change,attempt=attempt:collector.admission({**packet,**change},attempt))
    raw=basis.module_source();assert raw.count('e2b_prospective_offpolicy_parent_v2')==2
    raw=raw.replace('e2b_prospective_offpolicy_parent_v2','e2b_prospective_offpolicy_parent_v3')
    changed=worker.replace(raw,"packet['task_id']=='fastapi_14301'","packet['task_id']==_next_task")
    check('terminal source inverse is only task literal',changed.replace("packet['task_id']==_next_task","packet['task_id']=='fastapi_14301'")==raw)
    old_reader=(HERE/'e2b_next_TRAIN_collector_readout_resume_20261008.py').read_text()
    check('CPU reader inverse only actual worker route',Path(reader.__file__).read_text().replace('e2b_next_TRAIN_collector_v2_resume_20261008.py','e2b_next_TRAIN_collector_resume_20261008.py')==old_reader)
    old_source=Path(old.__file__).read_text();new_source=Path(worker.__file__).read_text()
    oldhelper=old_source[old_source.index('def parent_admission():'):old_source.index('\n\ndef resource_task_collector')]
    newhelper=new_source[new_source.index('def admission_terminal('):new_source.index('\n\ndef resource_task_collector')]
    oldbinding="    import e2b_offpolicy_parent_v1 as parent_basis\n    # All private derived admissions call this original body; only actual TRAIN task literal changes.\n    parent_basis.admission=parent_admission()\n"
    oldcall="runtime=original.prepared();scope=runtime.main.__globals__;scope['__file__']=str(Path(__file__).resolve())"
    newcall="runtime=bind_parent_task(original.prepared());scope=runtime.main.__globals__;scope['__file__']=str(Path(__file__).resolve())"
    inverse=new_source.replace(newhelper,oldhelper).replace(newcall,oldbinding+oldcall)
    # The deleted binding occupied its original pre-import site, not the later preparation line.
    expected=old_source.replace(oldhelper,newhelper).replace(oldbinding,'').replace(oldcall,newcall)
    check('entire worker source exact three declared seams only',expected==new_source)
    reject('rebind rejects nonoriginal already-task7 terminal code',lambda:worker.bind_parent_task(runtime),
           'Actual terminal admission no longer equals pinned original source')
    from contextlib import redirect_stdout
    import io
    for label,module in [('worker',worker),('reader',reader)]:
        stream=io.StringIO()
        with patch.object(sys,'argv',[module.__file__]),redirect_stdout(stream):module.main()
        check(label+' remains defaultoff without services',json.loads(stream.getvalue()).get('GPU_HTTP_framework_calls',
            json.loads(stream.getvalue()).get('GPU_HTTP_Docker_framework_calls'))==0)
    check('no framework or CUDA modules imported','torch' not in sys.modules and 'vllm' not in sys.modules)
    wall=time.monotonic()-began;rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    assert wall<110 and rss<2*2**30
    return {'schema':'e2b_next_TRAIN_private_recursive_admission_CPU_proof_v2','status':'PASS','checks':checks,'check_count':len(checks),
        'worker':{'path':worker.__file__,'sha256':sha(worker.__file__)},'reader':{'path':reader.__file__,'sha256':sha(reader.__file__)},
        'original_failed_job':'e2b_next_TRAIN7_K6_collectors_resume_20261008_gpu0_v2','original_failure_preserved':True,
        'original34source_math_checks_reused':{'path':str(HERE/'e2b-next-TRAIN-group-resume-20261008-CPU-proof-v1.json'),'sha256':sha(HERE/'e2b-next-TRAIN-group-resume-20261008-CPU-proof-v1.json')},
        'CPU':{'wall_seconds':wall,'peak_RSS_bytes':rss,'affinity':sorted(os.sched_getaffinity(0)),'math_threads':1,'GPU_HTTP_Docker_framework_subprocess_calls':0},
        'external_stubs':external,'scope':'Actual prepared Parent construction, full recursive admission chain with only external proof/owner/head and original agent-env subprocess probes isolated. Every task/resource/phase/graph/observer/mandatory source guard executes; no live-owner or density requalification claimed. Original learner8192/limits/objective unchanged.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);a=parser.parse_args();result=run()
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':result['status'],'checks':result['check_count'],'CPU':result['CPU']}))
