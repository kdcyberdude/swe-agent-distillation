"""Project the exclusive six-card lease to original GPU0 actor/GPU2 learner."""
import importlib.util
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
UUIDS = ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
    'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
    'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011']


if __name__ == '__main__':
    if '--run' not in sys.argv:
        print('{"default_off":true,"GPU_calls":0}')
    else:
        assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == UUIDS
        assert set(range(14)) <= os.sched_getaffinity(0)
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(UUIDS[i] for i in (0,2))
        os.environ['BASELINE32K_SMALL_GRPO_ROOT_ADMITTED'] = '1'
        sys.path.insert(0,str(HERE))
        path = HERE/'baseline32k-small-grpo-cycle-entry-v11.py'
        spec = importlib.util.spec_from_file_location('_baseline_original_cycle_prefix04',path)
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        entry.main()
