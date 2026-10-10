"""Held V4 original six; complete imported predecessor registry, no admission."""
import hashlib
from pathlib import Path

_v4_here = Path(__file__).resolve().parent
_v4_prefix = 'sft31-current-gate-up-base-cache-resume-20261010-'
_v4_path = _v4_here / (_v4_prefix + 'prepare-v3.py')
_v4_raw = _v4_path.read_bytes()
assert hashlib.sha256(_v4_raw).hexdigest() == '9ad33d621a1e07a1d60023506b0bc8e4fcd12dc5de5036c10560457a9542f16d'
_v4_original = _v4_raw.decode()
_v4_source = _v4_original.replace('-v3', '-v4').replace('_learner_v3', '_learner_v4').replace('_20261010_v3', '_20261010_v4')
assert _v4_source.replace('-v4', '-v3').replace('_learner_v4', '_learner_v3').replace('_20261010_v4', '_20261010_v3') == _v4_original
_v4_namespace = dict(__name__='private_frozen_V3_preparation', __file__=__file__)
exec(compile(_v4_source, __file__ + ':whole_V3_preparation_name_inverse', 'exec'), _v4_namespace)
worker = _v4_namespace['worker']
ref = _v4_namespace['ref']
_v4_prior_build = _v4_namespace['build']


def build(mode='integration', proof=None):
    plan = _v4_prior_build(mode, proof)
    metadata = (('prepare-integration-v2.json', '0414b7374d610d6c08de5434261601cb8d07656d5a178a90d69cac336955bddf', 'source_sha256'),
                ('integration-proof-v3.json', 'ce33fb07ab3b82fe5baf3ed254290806963ae573615ce5e62b6f2e77f3788ac9', 'reviewed_source_sha256'))
    registry = dict(plan['source_sha256'])
    for suffix, expected, field in metadata:
        path = _v4_here / (_v4_prefix + suffix)
        record = ref(path)
        worker.require(record['sha256'] == expected, 'Frozen predecessor closure metadata')
        for name, digest in worker.read(path)[field].items():
            worker.require(name not in registry or registry[name] == digest, 'Exact predecessor source pin agreement')
            registry[name] = digest
        registry[record['path']] = record['sha256']
    for version in (2, 3):
        for suffix in ('worker', 'controller', 'prepare', 'integration-proof'):
            record = ref(_v4_here / (_v4_prefix + f'{suffix}-v{version}.py'))
            registry[record['path']] = record['sha256']
        for suffix in (f'integration-proof-v{version}.json', f'guide-v{version}.md', f'prepare-integration-v{version}.json'):
            record = ref(_v4_here / (_v4_prefix + suffix))
            registry[record['path']] = record['sha256']
    plan['source_sha256'] = registry
    return plan


_v4_namespace['build'] = build
if __name__ == '__main__':
    _v4_namespace['main']()
