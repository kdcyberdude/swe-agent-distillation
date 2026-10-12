"""Original learner q rejection with passive local21/25 KV and current controls."""
from pathlib import Path
from types import FunctionType,SimpleNamespace
depth_source=__import__('baseline32k-large-grpo-depth-sweep-learner-worker-v1')
globals().update({name:value for name,value in vars(depth_source).items() if not name.startswith('__')})
observer=__import__('baseline32k-large-grpo-depth-window-observer-v1')
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-large-grpo-depth-window-learner-PREP-v1.json'
AP=HERE/'baseline32k-large-grpo-depth-window-learner-admitted-v1.json'
DEPTH_CONTROL=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-learner-depth-sweep-v1'
def operation():
    return dict(depth_source.operation(),local_full_KV_layers=[21,25],local_full_KV_positions=[586,1610],
        local_full_KV_D=256,local_full_KV_heads=16,local_full_KV_bytes=33554432,
        all60_original_current_fields_repeatability_required=True)
validate_plan=FunctionType(depth_source.validate_plan.__code__,dict(depth_source.validate_plan.__globals__,operation=operation),depth_source.validate_plan.__name__)
capacity_namespace=dict(depth_source.capacity_namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,validate_plan=validate_plan)
for name,value in depth_source.capacity_namespace.items():
    if isinstance(value,FunctionType) and value.__globals__ is depth_source.capacity_namespace:
        function=FunctionType(value.__code__,capacity_namespace,value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;capacity_namespace[name]=function
capacity_namespace['validate_plan']=validate_plan
capacity=SimpleNamespace(**capacity_namespace)
admission,queue_sources,rank_leases=capacity.admission,capacity.queue_sources,capacity.rank_leases
observed_parity=FunctionType(depth_source.scoped_parity.__code__,globals(),depth_source.scoped_parity.__name__)
def current_reproduced(value,reference):
    require([row['index'] for row in value['rows']]==[row['index'] for row in reference['rows']]==list(range(60)),
        'Complete60 current-control correspondence, no truncation')
    return all(row['fields'][field]['sha256']==old['fields'][field]['sha256']
        for row,old in zip(value['rows'],reference['rows']) for field in ('Q','KV_current','O'))
def scoped_parity(namespace,policy,segment,real,device,execution,evidence_output):
    try:return observed_parity(namespace,policy,segment,real,device,execution,evidence_output)
    finally:
        if Path(evidence_output).name=='rank1.parity.json':
            path=Path(evidence_output).with_name('rank1.learner-depth-sweep.json')
            if path.exists():
                reference=DEPTH_CONTROL/'worker/rank1.learner-depth-sweep.json'
                value=read(path);repeated=current_reproduced(value,read(reference))
                write(path.with_name('rank1.learner-depth-window-calibration.json'),dict(
                    original_all60_current_Q_KV_O_reproduced=repeated,original_depth_control=str(DEPTH_CONTROL),
                    original_depth_control_sha256=sha(reference),original_q_guard_changed=False,
                    local_window_layers=[21,25],local_window_positions=[586,1610],original_math_changed=False,
                    backward_steps=0,optimizer_steps=0,numerical_qualified=False,training_quality_qualified=False))
screen=FunctionType(depth_source.screen.__code__,dict(depth_source.screen.__globals__,scoped_parity=scoped_parity),depth_source.screen.__name__)
namespace=dict(depth_source.namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,capacity=capacity,
    admission=admission,queue_sources=queue_sources,rank_leases=rank_leases,screen=screen)
run=FunctionType(depth_source.run.__code__,namespace,depth_source.run.__name__)
main=FunctionType(depth_source.main.__code__,dict(depth_source.main.__globals__,run=run,admission=admission),depth_source.main.__name__)
if __name__=='__main__':main()
