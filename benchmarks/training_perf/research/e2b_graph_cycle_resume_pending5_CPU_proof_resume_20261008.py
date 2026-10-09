"""Tiny source/prefix/callback proof; no real archived density or services."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
WORKER=HERE/'e2b_graph_cycle_resume_pending5_collector_resume_20261008.py'
READER=HERE/'e2b_graph_cycle_resume_pending5_collector_readout_resume_20261008.py'
PREFIX=HERE/'e2b_graph_cycle_resume_prefix5_resume_20261008.py'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def run():
    began=time.monotonic();module=load(PREFIX,'pending5_prefix_proof')
    checks=[]
    def check(name,ok):
        assert ok,name
        checks.append({'name':name,'passed':True})
    def reject(name,callback):
        try:callback()
        except (ValueError,KeyError,StopIteration):check(name,True)
        else:check(name,False)
    seams=json.loads((HERE/'e2b-graph-cycle-resume-pending5-resume-20261008-source-seams-v1.json').read_text())
    for tag,path in [('worker',WORKER),('reader',READER)]:
        text=Path(seams[tag+'_basis']).read_text()
        for before,after in seams[tag+'_seams']:text=text.replace(before,after)
        check(tag+' exact forward source seams',text==path.read_text())
        check(tag+' math/source body inverse AST exact',ast.dump(ast.parse(text))==ast.dump(ast.parse(path.read_text())))
    identity={key:key for key in __import__('e2b_graph_cycle_resume_epoch_group_resume_20261008').POLICY_FIELDS}
    identity.update(base_model='gemma-4-E2B-it',precision='bf16',snapshot_sha256='snapshot',actor_worker_pid=100)
    second={**identity,'actor_worker_pid':200};common=module.policy(identity)
    rows=[]
    for index in range(5):
        actual=identity if index<3 else second
        segments=[{'input_ids':[10,20],'action_mask':[False,True],'old_logprobs':[None,-1.],'resum_segment_index':0}
                  for _ in range(8 if index==4 else 1)]
        rows.append({'attempt_index':index,'seed':module.SEEDS[index],'actor_identity':actual,'cycle_id':'cycle',
            'task_id':'fastapi_14301','snapshot_sha256':'snapshot','reset_observed':True,'tool_attempt':True,
            'reward':0.,'reward_source':'grader:original','policy_checkpoint':actual['policy_checkpoint'],
            'policy_version':actual['policy_version'],'policy_base':actual['base_model'],'policy_precision':actual['precision'],
            'base_checkpoint_sha256':actual['base_checkpoint_sha256'],'rollout_id':'cycle-attempt'+str(index),
            'environment_reset_id':'/fixture/attempt'+str(index),'segments':segments,'density_calls':[{} for _ in segments],
            'request_token_counts':[{'input_tokens':1,'output_tokens':1} for _ in segments]})
    links={'earned0to3':{'path':'earned','sha256':module.EARNED_SHA},
        'raw4_recovery':{'path':'recovery','sha256':'recoverysha'},'raw4_admitted_plan':{'path':'plan','sha256':'plansha'}}
    epoch0={'epoch_id':'epoch0','actor_identity':identity,'closed_owned_cleanup_verified':True}
    epoch1={'epoch_id':'epoch1','actor_identity':second,'closed_owned_cleanup_verified':True}
    entries=[{**module.geometry(row,i,row['actor_identity'],'cycle'),
        'record':{'path':'record'+str(i),'sha256':'recordsha'+str(i)},'epoch_id':'epoch0' if i<3 else 'epoch1',
        'actor_identity':row['actor_identity']} for i,row in enumerate(rows[:4])]
    earned={'schema':'e2b_graph_pending_collectors_independent_readout_v1',
        'status':'PARTIAL_PENDING_COLLECTORS_FAILURE_RETAINED','completed_indices':[0,1,2,3],'pending_indices':[4,5],
        'original_semantic_readout':{'owned_cleanup_verified':True},'common_policy':common,'logical_cycle_id':'cycle',
        'epochs':[epoch0,epoch1],'records':entries,'operation':{'job':'/fixture/job'}}
    recovered={'schema':'e2b_graph_archived_patch_collection_recovery_v1',
        'status':'ARCHIVED_REAL_ATTEMPT4_CANONICAL_FALSE_AND_ALL_RAW_Q_RECOVERED',
        'worker_sha256':module.RECOVERY_WORKER_SHA,'earned0to3':links['earned0to3'],
        'original_GPU_receipt_status':'FAILED_RETAINED','record_counted_once':True,
        'new_rollouts_GPU_HTTP_Docker_or_optimizer_calls':0,'original_8192_learner_guard_unchanged':True,
        'whole_cycle_or_update_or_quality_qualified':False,'automatic_promotion':False,
        'common_policy':common,'logical_cycle_id':'cycle','same_actual_actor_epoch':second,
        'plan_sha256':'plansha','canonical_regrade':{'earned':'canonical false receipt'},
        'original_semantic_checks':{'attempt_index':4,'seed':731735,'reward':0.,'real_tool_grader_and_all_q_verified':True},
        'eight_step_checks':{'attempt_index':4,'model_calls':8},'all_graph_and_committed_calls':[{}]*8,
        'CPU':{'wall_seconds':1.,'affinity':[45],'maximum_RSS_bytes':2**20},
        'record_summary':module.geometry(rows[4],4,second,'cycle'),
        'recovered_record':{'path':'record4','sha256':'recordsha4'}}
    executed={'dispatch_admitted':True,'default_off':False,'worker_sha256':module.RECOVERY_WORKER_SHA,
              'earned0to3':links['earned0to3'],'canonical_regrade':recovered['canonical_regrade']}
    objects={'earned':earned,'recovery':recovered,'plan':executed,**{'record'+str(i):row for i,row in enumerate(rows)}}
    original_pin,original_sha=module.pinned,module.sha
    module.pinned=lambda link:copy.deepcopy(objects[link['path']]);module.sha=lambda p:'epoch1'
    try:
        prefix=module.assemble(links)
        check('five real records counted once with pendingseed731736',prefix['completed_indices']==list(range(5))
              and prefix['pending_indices']==[5] and prefix['pending_seeds']==[731736])
        check('raw4 preserves existing second actual epoch',prefix['records'][4]['epoch_id']=='epoch1'
              and prefix['records'][4]['actor_identity']==second and len(prefix['epochs'])==2)
        check('separate specific raw4 qualification authority',prefix['records'][4]['qualification_authority']==links['raw4_recovery'])
        check('partial group cannot qualify learner/update/quality',not prefix['all_six_records_complete']
              and not prefix['learner_ceiling_admitted'] and not prefix['optimizer_or_quality_qualified'])
        module.validate_prefix(prefix);check('strict typed prefix roundtrip',True)
        for index,key,value in [(1,'attempt_index',0),(1,'seed',731731),(1,'environment_reset_id','/fixture/attempt0'),
                                (1,'rollout_id','cycle-attempt0'),(4,'reward',1.),(4,'actor_identity',identity)]:
            previous=rows[index][key];rows[index][key]=value
            reject('reject record'+str(index)+' '+key,lambda:module.assemble(links));rows[index][key]=previous
        for key,value in [('whole_cycle_or_update_or_quality_qualified',True),('record_counted_once',False),
                          ('new_rollouts_GPU_HTTP_Docker_or_optimizer_calls',1),('worker_sha256','foreign')]:
            previous=recovered[key];recovered[key]=value
            reject('reject recovery '+key,lambda:module.assemble(links));recovered[key]=previous
        previous=earned['epochs'][1]['closed_owned_cleanup_verified'];earned['epochs'][1]['closed_owned_cleanup_verified']=False
        reject('reject unclosed epoch',lambda:module.assemble(links));earned['epochs'][1]['closed_owned_cleanup_verified']=previous
        altered=copy.deepcopy(prefix);altered['pending_indices']=[4,5]
        reject('reject changed pending indices',lambda:module.validate_prefix(altered))
    finally:module.pinned,module.sha=original_pin,original_sha
    tree=ast.parse(WORKER.read_text());parent=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepared')
    collector=next(n for n in parent.body if isinstance(n,ast.FunctionDef) and n.name=='collectors')
    actual={**identity,'actor_worker_pid':300};called=[]
    row5=copy.deepcopy(rows[0]);row5.update(attempt_index=5,seed=731736,actor_identity=actual,
         environment_reset_id='/fixture/attempt5',rollout_id='cycle-attempt5')
    namespace={'validate_prefix':lambda p:prefix,'json':type('J',(),{'loads':staticmethod(lambda p:p)}),
        'PREFIX':type('P',(),{'read_text':lambda _:None})(),'policy':module.policy,'require':module.require,
        'geometry':module.geometry,'sha':lambda p:'prefixsha'}
    exec(compile(ast.Module(body=[collector],type_ignores=[]),'pending5-collector-proof','exec'),namespace)
    def capture(index,identity,cycle_id):called.append(index);return row5
    def forbidden(*a,**k):raise AssertionError('learner/reload must not execute')
    result=namespace['collectors'](collect_attempt=capture,identity=actual,cycle_id='cycle',
        learn_export=forbidden,actor_reload=forbidden,fresh_learner_reload=forbidden)
    check('callback invokes only pending5 no learned/reload functions',called==[5] and result['new_tool_attempts']==1
          and result['optimizer_steps'] is None and result['learner_or_export_or_restore_called'] is False)
    for old in (identity,second):
        reject('fresh actor cannot impersonate archived PID'+str(old['actor_worker_pid']),lambda old=old:
            namespace['collectors'](collect_attempt=capture,identity=old,cycle_id='cycle',learn_export=forbidden,
                                   actor_reload=forbidden,fresh_learner_reload=forbidden))
    for path in (WORKER,READER,PREFIX):
        proc=subprocess.run([sys.executable,str(path)],capture_output=True,text=True,check=True,timeout=5,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
        check(path.name+' defaultoff no services/framework/GPU',bool(json.loads(proc.stdout)))
    check('no framework imported',not any(x in sys.modules for x in ('torch','numpy','triton','transformers')))
    return {'schema':'e2b_pending5_source_prefix_callback_CPU_proof_v1','status':'PASS',
        'checks':checks,'checks_count':len(checks),'worker_sha256':module.sha(WORKER),'reader_sha256':module.sha(READER),
        'prefix_worker_sha256':module.sha(PREFIX),'proof_source_sha256':module.sha(__file__),
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'maximum_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'actual_raw4_or_pending5_density_assessed':False,'GPU_HTTP_Docker_framework_calls':0,
        'scope':'Fake immutable-authority prefix and exact collector callback/source inverse; old source admission reused, no live owner/model/actual new rollout exercised.'}


if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True))
