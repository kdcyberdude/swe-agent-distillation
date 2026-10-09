"""Tiny source/routing/real-record interface proofs; no rollout/framework/Docker."""
import ast
import copy
import inspect
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

import e2b_next_TRAIN_collector_resume_20261008 as worker
import e2b_next_TRAIN_group_resume_20261008 as group
import e2b_next_TRAIN_collector_readout_resume_20261008 as reader
from e2b_next_TRAIN_group_prespec_resume_20261008 import select
HERE=Path(__file__).resolve().parent


def run():
    began=time.monotonic();checks=[]
    def check(name,ok):assert ok,name;checks.append({'name':name,'passed':True})
    def reject(name,fn):
        try:fn()
        except ValueError:check(name,True)
        else:check(name,False)
    for file in (Path(worker.__file__),Path(reader.__file__)):
        done=subprocess.run([sys.executable,str(file)],capture_output=True,text=True,check=True,timeout=5)
        check(file.name+' defaultoff before framework/services',json.loads(done.stdout).get('GPU_HTTP_Docker_framework_calls',json.loads(done.stdout).get('GPU_HTTP_framework_calls'))==0)
    number,task,_,_,row=select();check('canonical originalSMALLv3 TRAIN selection7 and guarded6 rejection',number==7 and task=='fastapi_13786')
    code=group.geometry_source();before="row['task_id'] == 'fastapi_14301'"
    raw=Path(group.basis.__file__).read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='geometry')
    check('record geometry inverse only actual task literal',code.replace("row['task_id'] == TASK",before)==ast.get_source_segment(raw,node))
    seams=json.loads((HERE/'e2b-next-TRAIN-group-resume-20261008-episode-source-seams-v1.json').read_text())
    raw=Path(seams['basis']['path']).read_text()
    for a,b in seams['seams']:
        assert a in raw;raw=raw.replace(a,b)
    check('public collector exact task/reset constants only source inverse',raw==worker.EPISODE.read_text())
    packet=copy.deepcopy(json.loads((HERE/'e2b-graph-cycle-resume-pending5-resume-20261008-preparation-v1.json').read_text())['packet'])
    reset=json.loads((HERE/'e2b-next-TRAIN-group-resume-20261008-snapshot-reset-evidence-v1.json').read_text())
    packet['task_id']=task;packet['identity']['snapshot_sha256']=reset['snapshot']['sha256'];packet['cycle_id']='E2BTRAIN7_PROOF'
    check('new task same original sixseeds/resources/learner cap accepted',group.task_gate(packet)['instance_id']==task)
    for name,change in [('oldtask',{'task_id':'fastapi_14301'}),('quarantinedrich',{'task_id':'rich_3882'}),
                        ('seedvariance repair',{'seeds':[1,2,3,4,5,6]}),('learnerceilingraise',{'learner_sequence_max':13187})]:
        changed={**packet,**change};reject(name,lambda:group.task_gate(changed))
    changed=copy.deepcopy(packet);changed['identity']['snapshot_sha256']='0'*64;reject('old or foreign snapshot',lambda:group.task_gate(changed))
    check('no framework before prepared source wiring','torch' not in sys.modules)
    runtime=worker.prepared()
    check('prepared private imports remain source-only','torch' not in sys.modules)
    check('actual collector CLI resolves newtask source route',runtime.main.__globals__['_offpolicy_collect'] is worker.collector_run
          and runtime.main.__globals__['__file__']==str(Path(worker.__file__).resolve()))
    check('all original guards keep8192 no actual learner call', '_next_geometry' in runtime.Parent._collect.__code__.co_names
          and 'preflight' not in runtime.Parent._collect.__code__.co_names)
    check('Docker name task suffix actualPID kept', '-fastapi_13786' in runtime.main.__globals__['docker_intent'].__code__.co_consts
          and 'getpid' in runtime.main.__globals__['docker_intent'].__code__.co_names)
    check('source declaration sharedgraph nativehead/sampler unchanged', 'graph.install' not in Path(worker.__file__).read_text()
          and worker.ORIGINAL_SHA==worker.sha(worker.ORIGINAL))
    identity=copy.deepcopy(packet['identity']);identity['actor_worker_pid']=54321
    def record(index,reward=0):
        return {'attempt_index':index,'seed':group.SEEDS[index],'actor_identity':identity,'cycle_id':packet['cycle_id'],
            'task_id':task,'snapshot_sha256':identity['snapshot_sha256'],'reset_observed':True,'tool_attempt':True,
            'reward':reward,'reward_source':'grader:CPU-fake-interface-only','policy_checkpoint':identity['policy_checkpoint'],
            'policy_version':identity['policy_version'],'policy_base':identity['base_model'],'policy_precision':identity['precision'],
            'base_checkpoint_sha256':identity['base_checkpoint_sha256'],'rollout_id':f'new-group-{index}','environment_reset_id':f'/fake-reset/{index}',
            'segments':[{'input_ids':[1,2,3],'action_mask':[False,False,True],'old_logprobs':[None,None,-1.], 'resum_segment_index':0}],
            'density_calls':[{}],'request_token_counts':[{'input_tokens':2,'output_tokens':1}]}
    check('newrecord geometry fake same actualsource contract',group.geometry(record(0),0,identity,packet['cycle_id'])['actions']==1)
    for name,key,value in [('foreigntask','task_id','fastapi_14301'),('wrongseed','seed',0),('foreignactor','actor_identity',{}),('fabricatedreward','reward',.5)]:
        x=record(0);x[key]=value;reject(name,lambda:group.geometry(x,0,identity,packet['cycle_id']))
    def forbidden(*args,**kwargs):raise AssertionError('No learner/export/reloads in collector-only')
    for label,rewards in [('allzero',[0]*6),('allone',[1]*6),('genuinevariancefake',[0,1,0,0,1,0])]:
        seen=[]
        def collect(index,actual,cycle):
            assert actual is identity and cycle==packet['cycle_id'];seen.append(index);return record(index,rewards[index])
        result=runtime.next_collectors(collect_attempt=collect,identity=identity,cycle_id=packet['cycle_id'],
            learn_export=forbidden,actor_reload=forbidden,fresh_learner_reload=forbidden)
        check(label+' all6 once oneactor and no learner',seen==list(range(6)) and result['rewards']==rewards
              and result['learner_or_export_or_reload_or_restore_called'] is False
              and result['original_zero_variance_skip_required']==(len(set(rewards))==1))
    def repeated(index,*args):
        x=record(index);x['environment_reset_id']='/duplicate';return x
    reject('duplicate independently reset attempt',lambda:runtime.next_collectors(collect_attempt=repeated,identity=identity,cycle_id=packet['cycle_id'],
        learn_export=forbidden,actor_reload=forbidden,fresh_learner_reload=forbidden))
    for name in ('learn','_learner_phase','reload_actor'):
        reject('forbid '+name,lambda:getattr(runtime.Parent,name)(None))
    tree=ast.parse((HERE.parents[2]/'benchmarks/resum_training.py').read_text());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='rollout_advantages')
    scope={'math':math,'Rollout':SimpleNamespace};exec(compile(ast.Module(body=[function],type_ignores=[]),'original-advantages','exec'),scope)
    for reward in (0,1):
        advantages=scope['rollout_advantages']([SimpleNamespace(task_id=task,rollout_id=str(i),reward=reward) for i in range(6)])
        check('original completeuniform'+str(reward)+' populationstd givesallzeroadvantage',set(advantages.values())=={0.})
    actual=reader.admission_basis.admitted;bound=__import__('types').FunctionType(actual.__code__,{**actual.__globals__,'WORKER':reader.WORKER})
    check('strict CPU admission reused originalcodeobject unchanged',bound.__code__ is actual.__code__ and reader.BASIS_SHA==worker.sha(reader.admission_basis.__file__))
    check('newtaskreader alloriginal episode/q/terminal/graph/steps helpers reused','original_episode(record,runtime,core)' in Path(reader.__file__).read_text()
          and 'graph.project_witness(call)' in Path(reader.__file__).read_text())
    check('no framework/service imports after allproofs','torch' not in sys.modules)
    result={'schema':'e2b_next_TRAIN_group_CPU_source_interface_proof_v1','status':'PASS','checks':checks,'checks_count':len(checks),
        'worker_sha256':worker.sha(worker.__file__),'reader_sha256':worker.sha(reader.__file__),'group_sha256':worker.sha(group.__file__),
        'proof_source_sha256':worker.sha(__file__),'CPU_affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_HTTP_Docker_framework_calls':0,
        'scope':'Source/prepared actualcode wiring and fake record/callback interfaces only; no newtask rollout/reward/density/currentmodel/wholecycle accuracy evidence. Full synthetic jobarchive admission reused unchanged pending5 helper, not repeated here.'}
    out=HERE/'e2b-next-TRAIN-group-resume-20261008-CPU-proof-v1.json'
    with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':'PASS','checks_count':len(checks),'wall_seconds':result['wall_seconds'],'peak_RSS_bytes':result['peak_RSS_bytes']}))
if __name__=='__main__':run()
