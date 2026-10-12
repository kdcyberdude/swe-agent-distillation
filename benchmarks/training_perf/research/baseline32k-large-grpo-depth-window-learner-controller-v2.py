"""Preserve actual original main globals, not the thin wrapper module dictionary."""
from pathlib import Path
from types import FunctionType
window_source=__import__('baseline32k-large-grpo-depth-window-learner-controller-v1')
WORKER=Path(__file__).with_name('baseline32k-large-grpo-depth-window-learner-worker-v2.py')
main=FunctionType(window_source.depth_source.main.__code__,dict(window_source.depth_source.main.__globals__,WORKER=WORKER),window_source.main.__name__)
if __name__=='__main__':main()
