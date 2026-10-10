"""Held SR V3: specific bounded raw JSON and aggregate metadata resource successor."""
import ast
import hashlib
from pathlib import Path

_v3_here = Path(__file__).resolve().parent
_v3_prefix = 'sft31-current-P2P-fused-pack-sustained-readout-resume-20261010-'
_v3_path = _v3_here / (_v3_prefix + 'reader-v2.py')
_v3_raw = _v3_path.read_text()
if hashlib.sha256(_v3_raw.encode()).hexdigest() != 'c3352613ed80ef7291e307256c0015799bab000580c6fce9eb1443437dcc5f47':
    raise ValueError('Frozen SR V2 canonical/root-contract control')

_v3_cap_before = "before=path.stat();cap=96*2**20 if path.name=='result.json' else 4*2**20"
_v3_cap_after = "before=path.stat();cap=96*2**20 if path.name=='result.json' else COST['raw_route_metadata_bytes'] if path.name in {f'raw-resident-route-rank{rank}.json' for rank in range(6)} else 4*2**20"
_v3_bind_before = "    original = pinned_source(TP + 'runtime-reader-v5.py')"
_v3_bind_after = _v3_bind_before + '\n    original = helpers.replace(original, ' + repr([(_v3_cap_before, _v3_cap_after)]) + ')'
_v3_resources = '    seams.extend(' + repr((
    ('source_meta_bytes=160 * 2**20, metadata_source_bytes=32 * 2**20,',
     'source_meta_bytes=384 * 2**20, metadata_source_bytes=256 * 2**20, raw_route_metadata_bytes=32 * 2**20,'),
    (_v3_bind_before, _v3_bind_after),
    ('    def read(self, path, expected=None):\n        result = original_read',
     '    def read(self, path, expected=None):\n        key = str(Path(path).resolve())\n        if key not in self.values:\n            size = Path(path).stat().st_size\n            require(self.bytes + size + _provider_bytes <= COST["metadata_source_bytes"], "Metadata/provider budget before read")\n            require(self.bytes + size + _provider_bytes + getattr(self, "source_bytes", 0) <= COST["source_meta_bytes"], "Source/metadata/provider budget before read")\n        result = original_read'),
)) + ')\n'
_v3_insert = "_v2_dynamic = _v2_dynamic.replace('    return change(source, seams)', " + repr(_v3_resources) + " + '    return change(source, seams)', 1)\n"
_v3_seams = (
    ('_v2_seams = (', _v3_insert + '_v2_seams = ('),
    (".replace('-v3.json', '-v2.json')", ".replace('-v3.json', '-v3.json')"),
    ("'actual-finite-gate-v3.json', 'actual-finite-gate-v2.json'", "'actual-finite-gate-v3.json', 'actual-finite-gate-v3.json'"),
    ('actual-reader-failure-v2.json', 'actual-reader-failure-v3.json'),
    ('sustained_actualN_reader_failure_v2', 'sustained_actualN_reader_failure_v3'),
)
_v3_source = _v3_raw
for _before, _after in _v3_seams:
    if _v3_source.count(_before) != 1:
        raise ValueError('One exact SR V3 resource seam: ' + _before[:80])
    _v3_source = _v3_source.replace(_before, _after, 1)
_v3_inverse = _v3_source
for _before, _after in reversed(_v3_seams):
    if _v3_inverse.count(_after) != 1:
        raise ValueError('One exact SR V3 resource inverse')
    _v3_inverse = _v3_inverse.replace(_after, _before, 1)
if _v3_inverse != _v3_raw:
    raise ValueError('Whole frozen SR V2 resource inverse')
ast.parse(_v3_source)
exec(compile(_v3_source, __file__ + ':whole_frozen_SRV2_resource_inverse', 'exec'), globals())
