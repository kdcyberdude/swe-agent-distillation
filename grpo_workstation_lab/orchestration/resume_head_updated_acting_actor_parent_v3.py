"""Unchanged exported-policy actor using the actual current-boot model receipt."""
from types import FunctionType

import resume_head_updated_acting_actor_parent_v2 as _boot_actor_source_v3

for name, value in _boot_actor_source_v3.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _boot_actor_source_v3.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _boot_actor_source_v3.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

MODEL_RECEIPT = LAB / 'reports/root_current_model_full_hash_and_identity_resume_v3.json'
_boot_prior_build = build


def build():
    receipt = load(MODEL_RECEIPT)
    assert receipt['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    manifest = _boot_prior_build()
    path = Path(_boot_actor_source_v3.__file__)
    manifest['source_sha256'][str(path.relative_to(ROOT))] = sha(path)
    manifest['current_boot_model_receipt'] = str(MODEL_RECEIPT)
    return manifest


if __name__ == '__main__':
    main()
