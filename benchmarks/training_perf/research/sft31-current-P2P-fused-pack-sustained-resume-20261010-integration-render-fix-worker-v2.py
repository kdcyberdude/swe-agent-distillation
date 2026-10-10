"""Default-off V2: freeze nested source providers before route mutation."""
import hashlib
import importlib.util
from pathlib import Path

_fix_here = Path(__file__).resolve().parent
_fix_v1 = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-'
_fix_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-'
_fix_source = (_fix_here / (_fix_v1 + 'worker-v1.py')).read_text()
if hashlib.sha256(_fix_source.encode()).hexdigest() != '61606fff7da6303c01a3448e23070dd7844d39f29f61f8c9dc56d4c405d06a6a':
    raise ValueError('Frozen V1 worker provider')
_fix_spec = importlib.util.spec_from_file_location('exact_V2_inverse', _fix_here / 'sft31-current-ten-minute-sustained-resume-20261010-installer-v1.py')
_fix_seams = importlib.util.module_from_spec(_fix_spec); _fix_spec.loader.exec_module(_fix_seams)
_fix_rendered = _fix_seams.change(_fix_source, (
    ("PREFIX = '" + _fix_v1 + "'", "PREFIX = '" + _fix_prefix + "'"),
    ("f'prepare-{mode}-v1.json'", "f'prepare-{mode}-v2.json'"),
    ("f'admitted-{mode}-v1.json'", "f'admitted-{mode}-v2.json'"),
    ("PREFIX + 'controller-v1.py'", "PREFIX + 'controller-v2.py'"),
    ('    route.raw_outer_source, route.route_main_source = cb.raw_outer_source, cb.route_main_source',
     '''    frozen_route, frozen_raw = NS(**vars(route)), NS(**vars(cb.base.raw))
    frozen_main = FunctionType(cb.route_main_source.__code__,
        {**cb.route_main_source.__globals__, 'worker': frozen_route}, 'frozen_centered_main_source')
    frozen_outer = FunctionType(cb.raw_outer_source.__code__,
        {**cb.raw_outer_source.__globals__, 'base': frozen_raw}, 'frozen_layer_shard_outer_source')
    route.raw_outer_source, route.route_main_source = frozen_outer, frozen_main''')))
exec(compile(_fix_rendered, __file__ + ':whole_V1_worker_inverse', 'exec'), globals())
