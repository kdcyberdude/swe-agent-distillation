"""Register the FP16-forward successor with unchanged full-length oracle gates."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / 'large_sft_variant_long_oracle_probe.py'
spec = importlib.util.spec_from_file_location('fp16_forward_long_oracle', BASE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
probe.VARIANTS = (*probe.VARIANTS, 'fused_fp16_forward')
original_pins = probe.runtime_source_pins


def runtime_source_pins(variant):
    pins = original_pins(variant)
    pins[str(Path(__file__))] = probe.numeric.sha(__file__)
    return pins


probe.runtime_source_pins = runtime_source_pins

if __name__ == '__main__':
    probe.main()
