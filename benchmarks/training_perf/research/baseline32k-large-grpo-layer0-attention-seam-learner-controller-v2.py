"""Same real leased controller; corrected review-descriptor retry worker route."""
from pathlib import Path
from types import FunctionType
prior=__import__('baseline32k-large-grpo-layer0-attention-seam-learner-controller-v1')
WORKER=Path(__file__).with_name('baseline32k-large-grpo-layer0-attention-seam-learner-worker-v2.py')
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,WORKER=WORKER),prior.main.__name__)
if __name__=='__main__':main()
