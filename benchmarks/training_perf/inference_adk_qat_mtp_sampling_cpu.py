"""GPU-free queue entry for the retained native sampling-state comparison."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    script = Path(__file__).resolve().parents[1] / 'inference_records/performance/e2b_qat_20261017/preparation/native_sampling_v460/close_v463.py'
    runpy.run_path(str(script), run_name='__main__')
