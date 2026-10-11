"""Private extension only; native worker admission occurs inside runtime_extension."""
import hashlib
from pathlib import Path
from types import ModuleType
if __name__=='__main__':
    print('DEFAULT_OFF_NATIVE_GRAPH_M2')
else:
    path=Path(__file__).with_name('e2b-grpo-native-M2-graph-prep-resume-20261011-provider-v1.py')
    raw=path.read_bytes()
    module=ModuleType('_private_graph_M2_extension');module.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(module));NativeM2Witness=module.runtime_extension()
