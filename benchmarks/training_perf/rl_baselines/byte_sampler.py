"""Use a private copied collector; leave all other workers' sampler sources intact."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = Path('/alex/gemma_swe_artifacts/rl_baselines_20261013/byte_collector_v2')
ORIGINAL = HERE.parent / 'research/gspo_mfu10_20261013_root_v1/live_measurement_v1/measurement_host.py'
allowed_owners = None


def start_counter_host(durable, output, cid, record, plan):
    spec = importlib.util.spec_from_file_location('rl_baseline_private_byte_host', ORIGINAL)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.BUILD = BUILD
    module.BINARY = BUILD / 'collector'
    module.BINARY_SHA = json.loads((BUILD / 'build.json').read_text())['binary_sha256']
    if allowed_owners is not None:
        module.allowed_owners = allowed_owners
    return module.start_counter_host(durable, output, cid, record, plan)
