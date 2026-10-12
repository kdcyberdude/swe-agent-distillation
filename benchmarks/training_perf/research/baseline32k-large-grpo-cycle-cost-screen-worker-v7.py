"""Held longest native wave21: original two real rows and four T2 pads, no Adam."""
import math
from pathlib import Path
from types import FunctionType,SimpleNamespace
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v6')
HERE,ROOT=prior.HERE,prior.ROOT
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v7.json'
AP=HERE/'baseline32k-large-grpo-cycle-cost-screen-admitted-v7.json'

def operation():
    value=prior.operation()
    value.update(recipe='large_grpo_original_long_context_native_wave_cost_screen',
        selector='actual_original_parallel_wave_21',real_owner_ranks=[0,1],native_T2_padding_ranks=[2,3,4,5],
        real_call_count=2,actual_native_parallel_wave=21,
        prerequisite='actual_closed_first_wave_cost6_parity_and_finite_partial_gradients')
    return value

validate_plan=FunctionType(prior.validate_plan.__code__,dict(prior.validate_plan.__globals__,operation=operation),prior.validate_plan.__name__)
capacity_namespace=dict(prior.capacity_namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,validate_plan=validate_plan)
for name,value in prior.capacity_namespace.items():
    if isinstance(value,FunctionType) and value.__globals__ is prior.capacity_namespace:
        function=FunctionType(value.__code__,capacity_namespace,value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;capacity_namespace[name]=function
capacity_namespace['validate_plan']=validate_plan
require,read,sha=(capacity_namespace[name] for name in ('require','read','sha'))
rank_leases=capacity_namespace['rank_leases']
load=prior.load
parity_receipt,scoped_parity=prior.parity_receipt,prior.scoped_parity

def first_wave6_pass():
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-parallel-wave-cost-screen-v6'
    require((job/'receipt.json').is_file(),'HOLD: actual closed cost6 receipt is required')
    receipt=read(job/'receipt.json')
    require(receipt['label']==job.name and receipt['exit_code']==0 and not receipt['timed_out']
        and receipt['gpus']==list(range(6)),'HOLD: cost6 must genuinely succeed before long-wave dispatch')
    paths=[job/'receipt.json',prior.PREP,prior.AP,job/'worker/launch.json']
    prep,admitted=read(prior.PREP),read(prior.AP)
    prior.validate_plan(prep,admitted)
    launch=read(job/'worker/launch.json')
    require(launch['plan_sha256']==sha(prior.AP),'Actual cost6 launched its source-bound AP')
    for rank in range(6):
        screen_path=job/f'worker/rank{rank}.screen.json';result_path=job/f'worker/rank{rank}.result.json'
        screen,result=read(screen_path),read(result_path);p=screen['selected_call_parity']
        require(screen['rank']==result['rank']==rank and screen['selection']['parallel_wave_index']==0
            and screen['selection']['original_flat_segment_index']==rank and screen['selection']['real_segment'] is True,
            'Actual original six-real cost6 selection')
        require(p['selected_call_parity_passed'] is True and p['mean_limit']==.02 and p['max_limit']==.10
            and math.isfinite(p['mean_abs_error']) and p['mean_abs_error']<=.02
            and math.isfinite(p['max_abs_error']) and p['max_abs_error']<=.10,'HOLD: unchanged original cost6 parity limits')
        require(screen['complete_K6_calls']==128 and screen['complete_K6_actions']==93395
            and screen['gradient_reduction']['parameters']==220 and screen['gradient_reduction']['world_size']==6
            and math.isfinite(screen['partial_mean_gradient_norm_FP32']) and screen['partial_mean_gradient_norm_FP32']>0
            and screen['adapter_unchanged'] is True and screen['optimizer_steps']==result['optimizer_steps']==0
            and screen['complete_cycles']==result['complete_cycles']==0 and result['raw_cleanup_complete'] is True,
            'HOLD: cost6 finite nonzero original partial gradients and unchanged adapters/cleanup')
        require(result['diagnostic']==screen,'Actual cost6 screen/result closure')
        paths.extend((screen_path,result_path))
    return {'scope':'Actual cost6 first-wave diagnostic prerequisite only; no full-group/cycle/quality qualification',
        'sources':{str(path):sha(path) for path in paths}}

def admission(path):
    plan=capacity_namespace['_native_admission'](path)
    require(read(plan['root_admission']['review']['path'])['first_wave6_pass_evidence']==first_wave6_pass(),
        'Actual long-wave admission binds retained cost6 success')
    return plan

def queue_sources(plan):
    return {**capacity_namespace['_native_queue_sources'](plan),**first_wave6_pass()['sources']}

capacity_namespace['_native_admission']=capacity_namespace['admission']
capacity_namespace['_native_queue_sources']=capacity_namespace['queue_sources']
capacity_namespace.update(admission=admission,queue_sources=queue_sources)
capacity=SimpleNamespace(**capacity_namespace)

def write(path,value):
    if Path(path).name.endswith(('.screen.json','.result.json')):
        value=dict(value,scope='Actual original native wave21: two real long-context calls plus four final nativeT2 rows; complete K6 normalization, no Adam/full-group/cycle/MFU qualification.',
            actual_diagnostic_real_calls=2,actual_native_parallel_wave=21,
            original_complete_K6_calls=128,original_complete_K6_actions=93395)
        if 'selected_call_parity' in value:value['selected_call_parity']=dict(value['selected_call_parity'],scope='Rank-specific native wave21 call only; no full-group qualification')
    capacity_namespace['write'](path,value)

def canonical_first(namespace,rollouts,advantages,rank):
    schedule=namespace['serialized_segment_schedule'](rollouts,advantages,rank=rank,world_size=6)
    require(namespace['_GROUP']['calls']==128 and namespace['_GROUP']['actions']==93395 and len(schedule)==22,'Actual original fullK6/native22-wave schedule')
    row=list.__getitem__(schedule,21);description=dict(schedule.descriptions[21])
    flat=[(r,s) for r in rollouts for s in r.segments]
    require(description['parallel_wave_index']==21 and row[3] is (rank<2),'Original last native wave ownership')
    if rank<2:
        r,s=flat[126+rank]
        require(row[0] is r and row[1] is s and row[2]==advantages[(r.task_id,r.rollout_id)]
            and description['original_flat_segment_index']==126+rank,'Exact original long-context real tuple')
    else:
        r,s=flat[0]
        require(row[0] is r and row[1].input_ids==s.input_ids[:2] and row[1].action_mask==(False,True)
            and row[1].old_logprobs==(None,0.) and row[2]==0. and description['original_flat_segment_index'] is None,
            'Exact original final nativeT2 tuple')
    return row,description

screen=FunctionType(prior.screen.__code__,dict(prior.screen.__globals__,canonical_first=canonical_first,write=write),prior.screen.__name__)
namespace=dict(prior.namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,capacity=capacity,
    admission=admission,queue_sources=queue_sources,rank_leases=rank_leases,require=require,read=read,sha=sha,write=write,load=load,screen=screen)
run=FunctionType(prior.run.__code__,namespace,prior.run.__name__)
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,run=run,admission=admission,require=require),prior.main.__name__)
if __name__=='__main__':main()
