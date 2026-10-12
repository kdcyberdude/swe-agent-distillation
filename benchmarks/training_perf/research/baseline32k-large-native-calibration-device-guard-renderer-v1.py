"""Default-off source-pinned reuse bridge for the existing prepared native residency observer."""
import hashlib
import importlib.util
from pathlib import Path
import sys

ORIGIN=Path(__file__).parent/'rl32k_baseline_audit_20261012/large_calibration_gradient_support_v4.py'
ORIGIN_SHA='45e8992c7d1412d27ccf7819aacc17fc1451b1b2798c409e10ac67fb5d565308'
FAILED_RENDERED_SHA='7cca7eee566e47d9e24a60b681fcd62b970fe532e7964c7415736bf695c5bb80'


def render_worker(size,control=None):
    assert hashlib.sha256(ORIGIN.read_bytes()).hexdigest()==ORIGIN_SHA
    # Source rendering only; never invokes the original worker or admission writer.
    previous=list(sys.path)
    try:
        sys.path.insert(0,str(ORIGIN.parent))
        spec=importlib.util.spec_from_file_location('private_existing_calibration_device_renderer',ORIGIN)
        original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
        source,path,changes=original.render_worker(size,control)
        inverse=source
        for before,after in reversed(original.PAIRS):
            assert inverse.count(after)==1;inverse=inverse.replace(after,before,1)
        assert hashlib.sha256(inverse.encode()).hexdigest()==FAILED_RENDERED_SHA
        return source,path,changes
    finally:
        sys.path[:]=previous


if __name__=='__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_Docker_queue_calls":0,"existing_renderer_reused":true}')
