"""Unchanged diagnostic controller routed to complete worker3 interface."""
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-cost-screen-controller-v2')
WORKER = prior.WORKER.parent / 'baseline32k-large-grpo-cycle-cost-screen-worker-v3.py'
main = FunctionType(prior.main.__code__, dict(prior.main.__globals__, WORKER=WORKER),
    prior.main.__name__)

if __name__ == '__main__':
    main()
