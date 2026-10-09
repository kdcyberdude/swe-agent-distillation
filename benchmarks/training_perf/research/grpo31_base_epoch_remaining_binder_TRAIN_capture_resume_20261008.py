"""Original grounded capture runner bound to the typed TRAIN BASE authority."""
from pathlib import Path
import hashlib
import sys

from grpo31_genuine_capture_resume_20261008 import bind_runner

SOURCE = Path(__file__).with_name('grpo31_genuine_capture_resume_20261008.py')
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != 'eee11bd2625fee561312feb2c43764907ab10086c7e4f22d04b50f29ee25a98f':
    raise ValueError('Frozen original grounded capture namespace route changed')


def main():
    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root / 'grpo_workstation_lab/adapters'), str(root / 'grpo_workstation_lab/orchestration'), str(root / 'benchmarks')]
    import fresh_grounded_K6_capture_runner_v1 as original
    import grpo31_base_epoch_remaining_binder_TRAIN_authority_resume_20261008 as authority
    return bind_runner(original, authority.common_namespace())['main']()


if __name__ == '__main__': main()
