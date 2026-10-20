"""Reuse the qualified host descriptor bound before the frozen quality controller."""
import argparse
import json
from pathlib import Path
import runpy

from inference_adk_qat_fd_run import admit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    proof = admit(json.loads(args.spec.read_text()))
    with (args.output.parent/'descriptor_admission.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2)+'\n')
    runpy.run_module('inference_adk_qat_mtp2_head_quality', run_name='__main__')
