"""Private descendant-aware collector; original samplers remain unchanged."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = Path('/alex/gemma_swe_artifacts/rl_baselines_20261013/byte_collector_v3')
ORIGINAL = HERE.parent / 'research/gspo_mfu10_20261013_root_v1/live_measurement_v1/measurement_host.py'
allowed_owners = None


def start_counter_host(durable, output, cid, record, plan):
    spec = importlib.util.spec_from_file_location('rl_baseline_private_byte_host_v3', ORIGINAL)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.BUILD = BUILD; module.BINARY = BUILD / 'collector'
    module.BINARY_SHA = json.loads((BUILD / 'build.json').read_text())['binary_sha256']
    original_start=module.Counters.start
    def bounded_start(self,seconds=960):
        # The requested ROI is900s. Close its immutable image after a60s
        # startup/edge guard, independently of a potentially long RL tail.
        return original_start(self,seconds=seconds)
    module.Counters.start=bounded_start
    if allowed_owners is not None:
        module.allowed_owners = allowed_owners
    return module.start_counter_host(durable, output, cid, record, plan)
