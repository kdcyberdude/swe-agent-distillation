"""Original bounded public collector with the new FP32-attention preflight.

The original collector/grader/capture implementation is loaded in a private
namespace. Only its learner/core bindings change; no episode starts at import.
"""
import hashlib
import importlib.util
from pathlib import Path

from e2b_full_cycle_learner_v3 import core, preflight

SOURCE = Path(__file__).with_name('e2b_public_episode_worker_v1.py')
SOURCE_SHA = '780cd716830fdba9733d986b4e23c6f12e1052f448cfceac02eb7bfaf0217967'


def prepared():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Original public collector source changed')
    spec = importlib.util.spec_from_file_location('_e2b_public_collector_v2', SOURCE)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.core, original.preflight = core, preflight
    return original


def run(packet, attempt, output):
    return prepared().run(packet, attempt, output)


def resident_matches(witness, identity):
    return prepared().resident_matches(witness, identity)


if __name__ == '__main__':
    prepared().main()
