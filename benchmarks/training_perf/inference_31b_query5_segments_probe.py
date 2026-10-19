"""Paired FP64 shortlist of native16-segment31B geometry; proxy inputs only."""
import argparse
import json
from pathlib import Path

from inference_adk_qat_attention_probe import run
from inference_31b_query5_geometry_probe import worker
from inference_31b_query5_segments import build


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true'); parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path); parser.add_argument('--reference',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.worker:
        worker(args.capture,args.reference,args.output,candidate_builder=build,
            candidate_name='native_segments16',exact_bytes=False)
    else: run(json.loads(args.spec.read_text()),args.output,worker_script=Path(__file__).name)
