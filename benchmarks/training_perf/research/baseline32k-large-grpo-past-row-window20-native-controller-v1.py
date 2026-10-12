"""Original90s native controller with private passive past-row runtime."""
from pathlib import Path
from types import FunctionType
stage_prior=__import__('baseline32k-large-grpo-depth-window-native-controller-v1')
globals().update({name:value for name,value in vars(stage_prior).items() if not name.startswith('__')})
runtime=__import__('baseline32k-large-grpo-past-row-window20-native-runtime-v1')
ENTRY=Path(__file__).resolve()
for name,value in vars(stage_prior).items():
    if isinstance(value,FunctionType) and value.__globals__ is vars(stage_prior):
        function=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;globals()[name]=function
if __name__=='__main__':main()
