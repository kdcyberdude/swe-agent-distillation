"""Same source-bound six-rank Q-only collector; depth observer worker route."""
from pathlib import Path
from types import FunctionType
prior=__import__('baseline32k-large-grpo-layer0-attention-seam-learner-controller-v2')
WORKER=Path(__file__).with_name('baseline32k-large-grpo-depth-sweep-learner-worker-v1.py')
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,WORKER=WORKER),prior.main.__name__)
if __name__=='__main__':main()
