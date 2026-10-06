"""Reuse the naturally closed six-card hardware calibration ownership protocol."""
from types import FunctionType
import launch_ROOT_hardware_calibration_six_v3 as previous

globals().update({name: value for name, value in vars(previous).items() if not name.startswith('__')})
O = G / 'experiments/HARDWAREVRAMCOPY6V1'
LEAF = G / 'adapters/hardware_VRAM_copy_six_v1.py'
READY = G / 'reports/hardware_VRAM_copy_six_v1_CPU_preparation.json'
for name, value in vars(previous).items():
    if isinstance(value, FunctionType) and value.__globals__ is vars(previous):
        code = value.__code__.replace(co_consts=tuple('hardware_VRAM_copy_six_complete_v1'
            if item == 'hardware_roofline_microbench_six_complete_v2' else item for item in value.__code__.co_consts))
        globals()[name] = FunctionType(code, globals(), value.__name__, value.__defaults__, value.__closure__)
old_build = build


def build():
    global READY_SHA
    READY_SHA = p.sha(READY)
    manifest, entry = old_build()
    manifest.update(kind='ROOT_six_VRAM_copy_reference_manifest_v1', unit='grpo-lab-hardwarevramcopy6v1.service')
    manifest['resource_request'].update(ports=[], cpu_threads=24, timeout_seconds=180)
    return manifest, entry


if __name__ == '__main__': main()
