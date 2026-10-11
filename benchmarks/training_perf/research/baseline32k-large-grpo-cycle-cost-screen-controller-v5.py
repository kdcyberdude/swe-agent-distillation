"""Unchanged bounded diagnostic controller routed to native-wave worker5."""
from types import FunctionType
prior = __import__('baseline32k-large-grpo-cycle-cost-screen-controller-v4')
WORKER = prior.WORKER.parent / 'baseline32k-large-grpo-cycle-cost-screen-worker-v5.py'
main = FunctionType(prior.main.__code__, dict(prior.main.__globals__,WORKER=WORKER),prior.main.__name__)
if __name__ == '__main__':main()
