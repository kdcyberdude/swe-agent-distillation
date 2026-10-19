"""Apply one recorded host submission-order change inside an experimental process."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import runpy

import inference_adk_qat_run as qat
from inference_adk_interleaved_lanes import interleave_lanes

ORIGINAL_RUN_SHA = '7a0666881254acc974c4109904ea363c0f9ec7e7722537c6b24e115f92bc18c7'


def install(source):
    original_path = Path(qat.__file__)
    if hashlib.sha256(original_path.read_bytes()).hexdigest() != ORIGINAL_RUN_SHA:
        raise ValueError('Original actor campaign source changed')
    original = inspect.getsource(qat.concurrent_campaign)
    needle = '    rows = []\n'
    if original.count(needle) != 1:
        raise ValueError('Original lane-construction boundary is ambiguous')
    expected = original.replace(needle, '    lanes = interleave_lanes(lanes)\n'+needle)
    if source.read_text() != expected:
        raise ValueError('Prepared campaign must contain exactly one lane-order insertion')
    # Keep the shared module on disk intact. Every other statement and all
    # original globals remain the same inside this explicitly opted-in process.
    qat.interleave_lanes = interleave_lanes
    exec(compile(expected, str(source), 'exec'), qat.__dict__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if spec.get('initial_lane_order') != 'replica_round_robin' or spec.get('kernel_profile'):
        raise ValueError('Require an explicit unprofiled lane-order comparison')
    source = Path(spec['prepared'])/'interleaved_campaign.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != spec['prepared_sources_sha256'][source.name]:
        raise ValueError('Prepared interleaved campaign changed')
    install(source)
    runpy.run_module('inference_adk_qat_mtp_adk', run_name='__main__')
