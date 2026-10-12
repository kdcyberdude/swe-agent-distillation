"""Original owned controller and resources; corrected passive runtime route only."""
from pathlib import Path
from types import FunctionType
depth_prior=__import__('baseline32k-large-grpo-depth-sweep-native-controller-v1')
globals().update({name:value for name,value in vars(depth_prior).items() if not name.startswith('__')})
runtime=__import__('baseline32k-large-grpo-depth-sweep-native-runtime-v2')
ENTRY=Path(__file__).resolve()
for name,value in vars(depth_prior).items():
    if isinstance(value,FunctionType) and value.__globals__ is vars(depth_prior):
        function=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;globals()[name]=function
if __name__=='__main__':main()
