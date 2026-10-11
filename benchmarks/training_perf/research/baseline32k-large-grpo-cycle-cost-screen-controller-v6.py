"""Unchanged actual six-rank diagnostic controller, worker6 route only."""
from types import FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-controller-v5')
WORKER=prior.WORKER.parent/'baseline32k-large-grpo-cycle-cost-screen-worker-v6.py'
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,WORKER=WORKER),prior.main.__name__)
if __name__=='__main__':main()
