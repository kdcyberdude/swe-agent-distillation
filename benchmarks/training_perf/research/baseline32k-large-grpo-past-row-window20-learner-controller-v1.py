"""Actual original controller globals preserved; new private past-row worker."""
from pathlib import Path
from types import FunctionType
stage_prior=__import__('baseline32k-large-grpo-depth-window-learner-controller-v2')
WORKER=Path(__file__).with_name('baseline32k-large-grpo-past-row-window20-learner-worker-v1.py')
main=FunctionType(stage_prior.main.__code__,dict(stage_prior.main.__globals__,WORKER=WORKER),stage_prior.main.__name__)
if __name__=='__main__':main()
