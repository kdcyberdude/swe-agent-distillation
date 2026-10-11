"""Unchanged six-rank Q-only collector; passive attention-seam worker route."""
from pathlib import Path
from types import FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-controller-v13')
WORKER=Path(__file__).with_name('baseline32k-large-grpo-layer0-attention-seam-learner-worker-v1.py')
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,WORKER=WORKER),prior.main.__name__)
if __name__=='__main__':main()
