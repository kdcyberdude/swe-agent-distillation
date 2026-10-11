"""Private native eager worker extension; root opt-in required before import."""
import hashlib
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
PROVIDER = HERE/'e2b-grpo-original-K6-native-M2-prep-resume-20261011-provider-v1.py'
PROVIDER_SHA = '2bd2086dfd979dcea74ba1d4695dd3cf297d2d65d08bdc534f5db108c56d0d75'

if __name__ == '__main__':
    print('DEFAULT_OFF_NATIVE_M2_EXTENSION')
else:
    raw = PROVIDER.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROVIDER_SHA:
        raise ValueError('Exact immutable native M2 provider')
    module = ModuleType('_e2b_original_K6_native_M2_provider'); module.__file__ = str(PROVIDER)
    exec(compile(raw, str(PROVIDER), 'exec'), vars(module))
    NativeM2Witness = module.runtime_extension()
