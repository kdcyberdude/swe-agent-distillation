"""CPU queue entrypoint for the source-pinned Humming operation audit."""
import os
from pathlib import Path
import runpy


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise ValueError('Humming closure must run without GPU devices')
    script = Path(__file__).resolve().parents[1]/'inference_records/performance/e2b_qat_20261017/preparation/close_humming_projection_v275.py'
    runpy.run_path(str(script), run_name='__main__')
