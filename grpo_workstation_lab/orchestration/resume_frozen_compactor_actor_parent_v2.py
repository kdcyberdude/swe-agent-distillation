"""Unchanged frozen compactor using the actual current-boot model receipt."""
from types import FunctionType

import resume_frozen_compactor_actor_parent_v1 as _prior

for name, value in _prior.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _prior.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _prior.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

MODEL_RECEIPT = LAB / 'reports/root_current_model_full_hash_and_identity_resume_v3.json'
_prior_build = build


def build():
    receipt = load(MODEL_RECEIPT)
    assert receipt['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    manifest = _prior_build()
    manifest['source_sha256'][str(Path(_prior.__file__).relative_to(ROOT))] = sha(Path(_prior.__file__))
    manifest['current_boot_model_receipt'] = str(MODEL_RECEIPT)
    return manifest


if __name__ == '__main__':
    main()
