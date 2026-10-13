"""Fresh v3 short/long gates for optional scaled-FP16 contractions."""
import importlib.util
from pathlib import Path
HERE = Path(__file__).resolve().parent
BASE = HERE / 'large_sft_batched_probe.py'
spec = importlib.util.spec_from_file_location('fp16_bounded_probe', BASE)
probe = importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)
probe.PROVIDER = HERE / 'large_sft_fp16_attention.py'
_original_identities = probe.source_identities


def source_identities():
    identities = _original_identities()
    for path in (Path(__file__), BASE, probe.PROVIDER, HERE/'large_sft_batched_attention.py', HERE/'large_sft_attention.py'):
        identities['files'][str(path)] = probe.numeric.sha(path)
    identities['candidate_arithmetic'] = 'Fused forward; scaled FP16 P/dS contractions; independent FP32 delta; global512/batch1 local1024/batch4'
    return identities


probe.source_identities = source_identities
if __name__ == '__main__':probe.main()
