"""Queue entry for retaining the independently closed frozen quality pair."""
from pathlib import Path
import runpy


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    runpy.run_path(str(root / 'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/retain_MTP1_head_FP32_quality_pair_goal45_v502_cache.py'), run_name='__main__')
