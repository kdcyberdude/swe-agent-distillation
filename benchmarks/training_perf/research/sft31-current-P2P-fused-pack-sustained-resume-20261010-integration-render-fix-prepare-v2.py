"""Source-only V2 preparation; immutable V1 providers, root admission separate."""
import hashlib
import importlib.util
from pathlib import Path

_fix_here = Path(__file__).resolve().parent
_fix_v1 = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-'
_fix_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-'
_fix_source = (_fix_here / (_fix_v1 + 'prepare-v1.py')).read_text()
if hashlib.sha256(_fix_source.encode()).hexdigest() != '067e8cac916ff241b2150e449c75876dd88cfb9e4a0fccf15d7e56a03528af83':
    raise ValueError('Frozen V1 preparation provider')
_fix_spec = importlib.util.spec_from_file_location('exact_V2_prepare_inverse', _fix_here / 'sft31-current-ten-minute-sustained-resume-20261010-installer-v1.py')
_fix_seams = importlib.util.module_from_spec(_fix_spec); _fix_spec.loader.exec_module(_fix_seams)
_fix_rendered = _fix_seams.change(_fix_source, (
    ("PREFIX = '" + _fix_v1 + "'", "PREFIX = '" + _fix_prefix + "'"),
    ("PREFIX + 'worker-v1.py'", "PREFIX + 'worker-v2.py'"),
    ("label = 'sft31_current_P2P_fused_pack_' + mode + '_resume_20261010_v1'", "label = 'sft31_current_P2P_fused_pack_' + mode + '_render_fix_resume_20261010_v2'"),
    ("PREFIX + 'controller-v1.py'", "PREFIX + 'controller-v2.py'"),
    ("f'queue-manifest-{mode}-v1.json'", "f'queue-manifest-{mode}-v2.json'"),
    ("path.name.endswith('proof-v1.json')", "path.name.endswith('proof-v2.json')"),
    ("PREFIX + 'proof-v1.json'", "PREFIX + 'proof-v2.json'"),
    ("    plan['source_sha256'] = registry", "    for path in (HERE / (_fix_v1 + 'worker-v1.py'), HERE / (_fix_v1 + 'controller-v1.py'), HERE / (_fix_v1 + 'prepare-v1.py'), HERE / (_fix_v1 + 'proof-v1.py')):\n        item = ref(path); registry[item['path']] = item['sha256']\n    plan['source_sha256'] = registry")))
exec(compile(_fix_rendered, __file__ + ':whole_V1_prepare_inverse', 'exec'), globals())
