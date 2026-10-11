"""Original cost worker with fresh append-only admission metadata paths."""
from pathlib import Path
from types import FunctionType, SimpleNamespace

prior = __import__('baseline32k-large-grpo-cycle-cost-screen-worker-v1')
HERE, ROOT = prior.HERE, prior.ROOT
ENTRY = Path(__file__).resolve()
PREP = HERE / 'baseline32k-large-grpo-cycle-cost-screen-PREP-v2.json'
AP = HERE / 'baseline32k-large-grpo-cycle-cost-screen-admitted-v2.json'
operation, validate_plan = prior.operation, prior.validate_plan
capacity_namespace = dict(prior.capacity_namespace, ENTRY=ENTRY, PREP=PREP, AP=AP)
for name, value in prior.capacity_namespace.items():
    if isinstance(value, FunctionType) and value.__globals__ is prior.capacity_namespace:
        function = FunctionType(value.__code__, capacity_namespace, value.__name__,
            value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        capacity_namespace[name] = function
capacity = SimpleNamespace(**capacity_namespace)
admission, queue_sources, rank_leases = capacity.admission, capacity.queue_sources, capacity.rank_leases
namespace = dict(prior.namespace, ENTRY=ENTRY, PREP=PREP, AP=AP, capacity=capacity,
    admission=admission, queue_sources=queue_sources, rank_leases=rank_leases)
run = FunctionType(prior.run.__code__, namespace, prior.run.__name__)
main = FunctionType(prior.main.__code__, dict(vars(prior), run=run, admission=admission),
    prior.main.__name__)

if __name__ == '__main__':
    main()
