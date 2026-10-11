"""Fresh private passive extension; no installed source mutation."""
import hashlib
from pathlib import Path
from types import ModuleType
PROVIDER=Path(__file__).resolve().with_name('e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-provider-v1.py')
PROVIDER_SHA='b6aa15d509a59bf9669b3d7a5b7cde1761c107077d5cda2d5932ee363a8fde57'
if __name__=='__main__':print('DEFAULT_OFF_PASSIVE_NATIVE_M2')
else:
    raw=PROVIDER.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PROVIDER_SHA:raise ValueError('Exact passive provider')
    module=ModuleType('_passive_native_M2');module.__file__=str(PROVIDER)
    exec(compile(raw,str(PROVIDER),'exec'),vars(module));NativeM2Witness=module.runtime_extension()
