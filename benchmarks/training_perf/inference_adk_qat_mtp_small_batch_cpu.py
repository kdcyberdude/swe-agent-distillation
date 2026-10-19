"""GPU-free queue entry for the native/split2 near32K model pair audit."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1] / 'inference_records/performance/e2b_qat_20261017/preparation/query5_small_batch_v451/close_models_v458.py'
    runpy.run_path(str(path), run_name='__main__')
