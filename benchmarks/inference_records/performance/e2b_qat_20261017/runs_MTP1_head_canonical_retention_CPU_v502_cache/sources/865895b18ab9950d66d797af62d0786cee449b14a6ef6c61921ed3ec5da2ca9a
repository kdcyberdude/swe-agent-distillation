"""Queue entry for complete MTP1 canonical-head witness retention."""
import argparse
import json
from pathlib import Path
import runpy


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True)
    root=Path(__file__).resolve().parents[2]
    namespace=runpy.run_path(str(root/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/MTP1_head_canonical_route_v502_cache/retain.py'),run_name='__main__')
    (args.output/'completion.json').write_text(json.dumps(namespace['report'],indent=2)+'\n')
