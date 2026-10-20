"""Queue entry for the nested-head MTP1 prospective source commit."""
from pathlib import Path
import runpy


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    runpy.run_path(str(root / 'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/commit_MTP1_head_canonical_route_v502_cache.py'), run_name='__main__')
