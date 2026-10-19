"""Check sixteen-slot interval accounting before reading the closed actor logs."""
from pathlib import Path
import runpy
import subprocess
import sys


if __name__ == '__main__':
    subprocess.run([sys.executable, '-m', 'unittest',
        'benchmarks.training_perf.test_inference_adk_setup_supply_v482'], check=True)
    script = Path(__file__).resolve().parents[1] / 'inference_records/performance/e2b_qat_20261017/preparation/analyze_supply_v482.py'
    runpy.run_path(str(script), run_name='__main__')
