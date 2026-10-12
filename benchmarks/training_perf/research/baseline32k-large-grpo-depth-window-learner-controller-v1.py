"""Original all6 q-only completion protocol with private passive-window worker."""
from pathlib import Path
from types import FunctionType
depth_source=__import__('baseline32k-large-grpo-depth-sweep-learner-controller-v1')
globals().update({name:value for name,value in vars(depth_source).items() if not name.startswith('__')})
WORKER=Path(__file__).resolve().with_name('baseline32k-large-grpo-depth-window-learner-worker-v1.py')
worker=__import__('baseline32k-large-grpo-depth-window-learner-worker-v1')
main=FunctionType(depth_source.main.__code__,globals(),depth_source.main.__name__)
if __name__=='__main__':main()
