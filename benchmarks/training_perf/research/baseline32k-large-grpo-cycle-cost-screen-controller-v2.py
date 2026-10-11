"""Unchanged diagnostic controller with the fresh worker2 metadata route."""
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-cost-screen-controller-v1')
WORKER = prior.HERE / 'baseline32k-large-grpo-cycle-cost-screen-worker-v2.py'
main = FunctionType(prior.main.__code__, dict(prior.main.__globals__, WORKER=WORKER),
    prior.main.__name__)

if __name__ == '__main__':
    main()
