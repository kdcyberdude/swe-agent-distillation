"""Original window learner arithmetic; fresh retry2 preparation/admission leaves."""
from pathlib import Path
from types import FunctionType,SimpleNamespace
window_source=__import__('baseline32k-large-grpo-depth-window-learner-worker-v1')
globals().update({name:value for name,value in vars(window_source).items() if not name.startswith('__')})
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-large-grpo-depth-window-learner-PREP-v2.json'
AP=HERE/'baseline32k-large-grpo-depth-window-learner-admitted-v2.json'
capacity_namespace=dict(window_source.capacity_namespace,ENTRY=ENTRY,PREP=PREP,AP=AP)
for name,value in window_source.capacity_namespace.items():
    if isinstance(value,FunctionType) and value.__globals__ is window_source.capacity_namespace:
        function=FunctionType(value.__code__,capacity_namespace,value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;capacity_namespace[name]=function
capacity=SimpleNamespace(**capacity_namespace)
admission,queue_sources,rank_leases=capacity.admission,capacity.queue_sources,capacity.rank_leases
namespace=dict(window_source.namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,capacity=capacity,
    admission=admission,queue_sources=queue_sources,rank_leases=rank_leases)
run=FunctionType(window_source.run.__code__,namespace,window_source.run.__name__)
main=FunctionType(window_source.main.__code__,dict(window_source.main.__globals__,run=run,admission=admission),window_source.main.__name__)
if __name__=='__main__':main()
