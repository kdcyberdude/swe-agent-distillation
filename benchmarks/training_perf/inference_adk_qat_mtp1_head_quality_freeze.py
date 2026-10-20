"""Queue entry for the prospective MTP1 FP32-head full-quality source freeze."""
from pathlib import Path
import runpy


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    runpy.run_path(str(root / 'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/commit_MTP1_head_quality_preparation_v502_cache.py'), run_name='__main__')
