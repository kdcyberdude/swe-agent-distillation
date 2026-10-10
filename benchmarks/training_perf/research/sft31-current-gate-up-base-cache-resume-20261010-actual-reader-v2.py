"""Held original-six V4 cache readout; whole frozen reader V1 routing/pin successor."""
import builtins
import hashlib
from pathlib import Path
from types import ModuleType

PREDECESSOR = Path(__file__).resolve().with_name('sft31-current-gate-up-base-cache-resume-20261010-actual-reader-v1.py')
_v2_raw = PREDECESSOR.read_bytes()
assert hashlib.sha256(_v2_raw).hexdigest() == '0e0ce68198f89e975917be58bb3bc4c55adb08e195de3c6ef2a9a34934ff15e0'
_v2_original = _v2_raw.decode()
_v2_changes = (
    ('47d104223ed51260ca131d851c5646fd21abc343649f97aa304fc6cac5236f68', 'f038e64dfc5f970ed6ed74ffe0f8b21d3c397f40eb266c47af720573fd14fc28'),
    ('79966eb61464d514cf50bd3810ea1343b62d5420ee369c8688631450cfbe3881', '6993e3b3c45c4ea8340b1df3aa8ea092eadbcfda335e08212fbbb726d8775102'),
    ('0414b7374d610d6c08de5434261601cb8d07656d5a178a90d69cac336955bddf', '50e8ea95cecee9bd9b289a60d2283f9968ca1041183c7a2fd03262d6e61b8541'),
    ('2ed3397b3bde832ba3a5c3301ac7986647f98e2b7deb3b6584c261e5a9067497', 'c6ba269aea61394d0ded6097e56dc22493376b47d9d8e0f9badd4a7bd6f74139'),
    ('bytes=4995', 'bytes=5020'),
    ("H / (PREFIX + 'root-admit-v2.py')", "H / (PREFIX + 'root-admit-v4-complete-provider-map-v1.py')"),
    ("current = meta.read(H / (PREFIX + 'prepare-integration-v2.json'), {'sha256': PREP_SHA})",
     "current = meta.read(H / (PREFIX + 'prepare-integration-v4.json'), {'sha256': PREP_SHA})"),
    ('sft31_current_gate_up_base_cache_integration_resume_20261010_v2', 'sft31_current_gate_up_base_cache_integration_resume_20261010_v4'),
    ("    for line in source.splitlines():\n        if 'worker-v4.py' in line or 'controller-v4.py' in line:\n            seams.append((line, line.replace('worker-v4.py', 'worker-v2.py').replace('controller-v4.py', 'controller-v2.py')))",
     "    # V4 cache and Ready V4 share suffixes; the cache PREFIX and new exact pins bind the family."),
    ("    seams += [('root-admit-v4.py', 'root-admit-v2.py'), ('prepare-{mode}-v4.json', 'prepare-{mode}-v2.json')]",
     "    seams += [('root-admit-v4.py', 'root-admit-v4-complete-provider-map-v1.py')]"),
    ("line.replace('-v4.json', '-v1.json')", "line.replace('-v4.json', '-v2.json')"),
    ('gate_up_base_cache_original6_runtime_source_closure_v1', 'gate_up_base_cache_original6_runtime_source_closure_v2'),
    ("('actual-finite-gate-v4.json', 'actual-finite-gate-v1.json')", "('actual-finite-gate-v4.json', 'actual-finite-gate-v2.json')"),
    ('gate_up_cache_original6_reader_failure_v1', 'gate_up_cache_original6_reader_failure_v2'),
    ('actual-reader-failure-v1.json', 'actual-reader-failure-v2.json'))
_v2_source = _v2_original
_v2_order = list(_v2_changes)
for _before, _after in _v2_order:
    assert _v2_source.count(_before) == 1 and _after not in _v2_source, _before
    _v2_source = _v2_source.replace(_before, _after)
_v2_inverse = _v2_source
for _before, _after in reversed(_v2_order):
    _v2_inverse = _v2_inverse.replace(_after, _before)
assert _v2_inverse == _v2_original, 'Whole frozen reader V1 routing/pin inverse; runtime/count/finite bodies unchanged'
_v2_namespace = ModuleType('private_cache_original6_reader_V2')
_v2_namespace.__file__ = __file__
_v2_namespace.exec = globals().get('exec', builtins.exec)
exec(compile(_v2_source, __file__ + ':whole_V1_cache_reader_pin_inverse', 'exec'), vars(_v2_namespace))
_v2_provider_load = _v2_namespace.load


def load():
    reader, provider = _v2_provider_load()
    reader._provider_bytes += len(_v2_raw)
    return reader, provider


_v2_namespace.load = load
for _name in ('H', 'PREFIX', 'WORKER_SHA', 'CONTROLLER_SHA', 'PREP_SHA', 'ROOT_HELPER', 'MLP_FORWARD_SHA',
              'change', 'require', 'LEASE', 'STATE', 'root_review_contract', 'prepared_workload', 'main'):
    globals()[_name] = getattr(_v2_namespace, _name)
if __name__ == '__main__':
    main()
