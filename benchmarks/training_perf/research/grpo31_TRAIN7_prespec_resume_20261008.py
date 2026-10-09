"""Original canonical TRAIN selector for the next held task after task6."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time
from types import FunctionType
import grpo31_base_epoch_remaining_binder_TRAIN_prespec_resume_20261008 as original

HERE=Path(__file__).resolve().parent
SOURCE=Path(original.__file__).resolve()
SOURCE_SHA='436f982bbcdfe0b50eea1a5aea2beff37cc44db4bfa0cca1248412b531318319'
TEMPLATE=HERE/'grpo31-base-remaining-independent-TRAIN-K6-persistent-resume-20261008-prespec-v2.json'
TEMPLATE_SHA='c84b08fc05460ed3b91948b10ac6a883160551d104666e263b3bbdd76b838c49'
OUTPUT=HERE/'grpo31-TRAIN7-independent-K6-resume-20261008-prespec-v1.json'

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def prescribe():
    if sha(SOURCE)!=SOURCE_SHA or sha(TEMPLATE)!=TEMPLATE_SHA:raise ValueError('Frozen canonical selector/persistent contract changed')
    scope=dict(original.prescribe.__globals__,PREVIOUS_TASK=6,__file__=str(Path(__file__).resolve()))
    call=FunctionType(original.prescribe.__code__,scope,original.prescribe.__name__,original.prescribe.__defaults__,original.prescribe.__closure__)
    call.__kwdefaults__=original.prescribe.__kwdefaults__
    selected=call();template=json.loads(TEMPLATE.read_text())
    if selected['task_number']!=7 or selected['instance_id']!='fastapi_13786':raise ValueError('Original next canonical TRAIN task changed')
    if any(selected[key]!=template[key] for key in ('seeds','group_size','objective','policy')):raise ValueError('Original objective/seeds/BASE changed')
    selected['selection_rule']=selected['selection_rule'].replace('task#5','task#6')
    selected['selection_trigger']='The independently prescribed next canonical TRAIN group follows the completed original task#6 group. Real complete uniform groups still skip the original optimizer; no nonuniform reward assumption or outcome-based task choice.'
    for key,value in template.items():
        if key not in selected:selected[key]=copy.deepcopy(value)
    for row in selected['attempts']:
        row.pop('ACTING_and_SUMMARY_owner_epochs_must_be_distinct_and_actual')
        row.update(ACTING_owner_and_SUMMARY_owner_are_distinct_actual_services=True,
            shared_unchanged_actual_owner_across_attempts_permitted_only_by_new_contract=True)
    selected.update(schema=template['schema'],status='HELD_INDEPENDENT_ORIGINAL_TRAIN7_STABLE_POLICY_EPOCH_PRESPEC',
        execution_preparation_complete=False,source_prespec_execution_contract_kind=template['source_prespec_execution_contract_kind'],
        pending_before_any_dispatch=['Fresh task7 native source routes/qualified cleanup and exact service templates',
            'Original positive execute/capacity and original strict audit/chunk/join source proof',
            'Root admission/current leases only; no old task outcomes or optimizer predecessor reused'],
        source_sha256={**selected['source_sha256'],str(SOURCE):SOURCE_SHA,str(TEMPLATE):TEMPLATE_SHA},
        original_selector_source={'path':str(SOURCE),'sha256':SOURCE_SHA},
        original_persistent_contract={'path':str(TEMPLATE),'sha256':TEMPLATE_SHA},
        canonical_previous_task_number=6,selection_reads_only_original_inputs=True)
    selected.pop('supersedes_owner_lifetime_source_plan_only',None)
    selected.pop('CPU_resources',None)
    return selected

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if not args.prepare:print('{"status":"DEFAULT_OFF","outcome_reads":0,"GPU_HTTP_framework_calls":0}');return
    started=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original selector110s')));signal.alarm(110)
    if sorted(os.sched_getaffinity(0))!=[45]:raise ValueError('Root CPU45 allocation required')
    value=prescribe();value['CPU_resources']={'affinity':[45],'wall_seconds':time.monotonic()-started,
        'peak_RSS_bytes':int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024,
        'GPU_HTTP_framework_optimizer_rollout_calls':0}
    with OUTPUT.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'path':str(OUTPUT),'sha256':sha(OUTPUT),'task_number':7,'instance_id':'fastapi_13786'}))
    signal.alarm(0)

if __name__=='__main__':main()
