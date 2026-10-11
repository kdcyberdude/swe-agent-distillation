"""Original leased six-rank controller; Q-only completion receipts, no update."""
from pathlib import Path
from types import FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-controller-v6')
WORKER=Path(__file__).with_name('baseline32k-large-grpo-cycle-cost-screen-worker-v10.py')
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,WORKER=WORKER),prior.main.__name__)
if __name__=='__main__':main()
