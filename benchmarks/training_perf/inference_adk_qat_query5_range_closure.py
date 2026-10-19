"""GPU-free entry for the source-derived five-query range audit."""
import os
from pathlib import Path
import runpy


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise ValueError('Five-query range closure requires no GPU devices')
    script = Path(__file__).resolve().parents[1] / 'inference_records/performance/e2b_qat_20261017/preparation/close_query5_range_v347.py'
    runpy.run_path(str(script), run_name='__main__')
