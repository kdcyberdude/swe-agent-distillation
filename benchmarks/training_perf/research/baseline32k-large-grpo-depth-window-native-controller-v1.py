"""Same original90s/all6 controller; private passive window runtime only."""
from pathlib import Path
from types import FunctionType
depth_source=__import__('baseline32k-large-grpo-depth-sweep-native-controller-v2')
globals().update({name:value for name,value in vars(depth_source).items() if not name.startswith('__')})
runtime=__import__('baseline32k-large-grpo-depth-window-native-runtime-v1')
ENTRY=Path(__file__).resolve()
for name,value in vars(depth_source).items():
    if isinstance(value,FunctionType) and value.__globals__ is vars(depth_source):
        function=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;globals()[name]=function
if __name__=='__main__':main()
