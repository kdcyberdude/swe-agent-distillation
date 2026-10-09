"""Independent next SMALL TRAIN task from its original protected v3 partition."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
INDEX=ROOT/'benchmarks/task_ids.json';PARTITION=ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json';DATA=ROOT/'data/tasks.jsonl'
EARNED=HERE/'e2b-graph-cycle-resume-pending5-readout-resume-20261008-result-v1.json'
SEEDS=list(range(731731,731737))

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def link(path):return {'path':str(path),'sha256':sha(path)}
def select():
    ids=json.loads(INDEX.read_text());contract=json.loads(PARTITION.read_text());parts=contract['partitions']
    roles={role:{t['instance_id'] for c in clusters for t in c['tasks']} for role,clusters in parts.items()}
    excluded=set().union(*(roles[role] for role in ('test','validation','quarantine')))
    train=roles['train']-excluded
    number,instance=min((n,task) for n,task in enumerate(ids,1) if n>5 and task in train)
    matches=[]
    with DATA.open('rb') as f:
        for line_number,line in enumerate(f,1):
            row=json.loads(line)
            if row['instance_id']==instance:matches.append((line_number,line,row))
    assert len(matches)==1 and number==7 and instance=='fastapi_13786'
    line_number,line,row=matches[0]
    return number,instance,line_number,line,row

def prescribe():
    n,task,line_no,line,row=select();earned=json.loads(EARNED.read_text())
    assert sha(EARNED)=='50dda36b4c62384f34314dffd10ba830017b9541ef156308b6b7117919bb7d44'
    assert earned['status']=='SIX_REAL_ATTEMPTS_MULTI_EPOCH_RECORDS_CLOSED' and earned['actual_real_rewards']==[0]*6
    reset=json.loads((HERE/'e2b-next-TRAIN-group-resume-20261008-snapshot-reset-evidence-v1.json').read_text())
    assert reset['instance_id']==task and reset['original_base_commit']==row['base_commit'] and reset['published_tree']==reset['upstream_tree']
    return {'schema':'e2b_next_original_protected_TRAIN_K6_prespec_v1','status':'HELD_NEW_COMPLETE_REAL_TRAIN_GROUP',
        'dispatch_admitted':False,'default_off':True,'task_number':n,'instance_id':task,'seeds':SEEDS,'group_size':6,
        'selection_rule':'Smallest canonical one-based task number >5 in original SMALL evaluation_contract_family_partition_v3 TRAIN minus test/validation/quarantine.',
        'selection_inputs_only':['canonical task index','original small protected v3 partition','original dataset row'],
        'new_task_outcomes_read':False,'variance_assumption':False,'rewards_selected_or_fabricated':False,
        'rejected_candidate':{'task_number':6,'instance_id':'rich_3882','reason':'TRAIN in large v2 contract but quarantined by original SMALL v3; rejected before dispatch without outcome reads.'},
        'dataset_row':{'path':str(DATA),'sha256':sha(DATA),'line_number':line_no,'raw_line_sha256':hashlib.sha256(line).hexdigest(),
            'repo':row['repo'],'base_commit':row['base_commit']},'snapshot_reset_evidence':link(HERE/'e2b-next-TRAIN-group-resume-20261008-snapshot-reset-evidence-v1.json'),
        'original_completed_group':link(EARNED),'original_completed_rewards':[0]*6,'original_zero_variance_learner_decision':'SKIP_OPTIMIZER_UNCHANGED',
        'old_attempts_reused_as_new_task':False,'policy_binding':'Same original fixed initial50projection acting LoRA bytes/model/math; new actual residentactor owner epoch, six freshly reset task7 attempts.',
        'collection_limits':{'episode_timeout_seconds':120,'max_steps':8,'max_output_tokens':512,'context':32768,'tool_seconds':30,
            'compaction_threshold':16384,'summary_max_tokens':512,'temperature':1.,'top_p':1.},
        'cycle_lifetime':{'parent_seconds':1200,'controller_seconds':1290,'queue_seconds':1320,'GPU':0,'CPU':5,'host_RAM_GiB':64,'GPU_added_cap_MiB':30000},
        'one_resident_actor_for_all6':True,'real_rewards_required':True,'all_six_original_denominator':True,
        'objective':'Original actual-q clipped-token surrogate, population reward std per COMPLETEK6, original compaction intervals/token normalization unchanged. Both uniformzero and uniformone rewards skipoptimizer; no guarantee variance.',
        'learner8192_guard_unchanged':True,'optimizer_update_admitted':False,'fullcycle_or_quality_qualified':False,
        'source_sha256':{str(p):sha(p) for p in (INDEX,PARTITION,DATA,Path(__file__),EARNED,HERE/'e2b-next-TRAIN-group-resume-20261008-snapshot-reset-evidence-v1.json')}}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');a=p.parse_args()
    if not a.prepare:print('{"status":"DEFAULT_OFF","outcome_reads":0,"GPU_HTTP_Docker_framework_calls":0}')
    else:
        started=time.monotonic();x=prescribe();x['CPU']={'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-started,
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_HTTP_Docker_framework_calls':0}
        out=HERE/'e2b-next-TRAIN-group-resume-20261008-prespec-v1.json'
        with out.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
        print(json.dumps({'path':str(out),'sha256':sha(out),'task_number':x['task_number'],'task_id':x['instance_id']}))
