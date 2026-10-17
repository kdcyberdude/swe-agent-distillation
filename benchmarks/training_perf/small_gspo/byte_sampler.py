"""Reuse the qualified descendant-aware passive collector for GSPO."""
import importlib.util
import json
from pathlib import Path

BUILD = Path('/alex/gemma_swe_artifacts/rl_baselines_20261013/byte_collector_v3')


def start_counter_host(durable, output, cid, record, plan):
    spec = importlib.util.spec_from_file_location('small_gspo_counter_host', Path(__file__).with_name('counter_host.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BUILD = BUILD
    module.BINARY = BUILD / 'collector'
    module.BINARY_SHA = json.loads((BUILD / 'build.json').read_text())['binary_sha256']
    return module.start_counter_host(durable, output, cid, record, plan)
