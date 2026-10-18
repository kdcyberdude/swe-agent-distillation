"""Run the pinned strict actual-update closer after its GPU receipt completes."""
from pathlib import Path
import runpy


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    runpy.run_path(str(root/'benchmarks/results/training_perf/small_sft70_20261016/compressed_MLP_scratch_actual_close_v1.py'),
                   run_name='__main__')
