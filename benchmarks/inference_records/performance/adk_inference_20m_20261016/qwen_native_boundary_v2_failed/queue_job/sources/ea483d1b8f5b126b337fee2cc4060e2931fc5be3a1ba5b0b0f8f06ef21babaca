"""Queue-owned observation of a frozen ADK runner and its real10minute campaign."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from inference_bench import sha, write
from inference_adk_metrics_10m import observe_campaign
from gpu_queue import UUIDS


def run(args, spec, configure=None):
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != UUIDS:
        raise ValueError('Reserve all pinned physical GPUs0–5, excluding6')
    prepared = Path(spec['prepared'])
    for name, digest in spec['prepared_sources_sha256'].items():
        if sha(prepared / name) != digest:
            raise ValueError(f'Prepared ADK source changed: {name}')
    preparation = Path(spec['image_prepare_completion'])
    ready = json.loads(preparation.read_text())
    if (sha(preparation) != spec['image_prepare_completion_sha256'] or not ready['completed']
            or ready['image_id'] != spec['image_id']):
        raise ValueError('Require the completed, CPU-checked serving image')
    probe = Path(spec['hardware_probe_completion'])
    if sha(probe) != spec['hardware_probe_completion_sha256'] or not json.loads(probe.read_text())['metric_access_passed']:
        raise ValueError('Require completed hardware-counter admission')
    image_id = subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', spec['image']], text=True).strip()
    if image_id != spec['image_id']:
        raise ValueError('Serving image changed since CPU preparation')
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(prepared))
    module = importlib.util.spec_from_file_location('frozen_adk_benchmark', prepared / 'benchmark.py')
    benchmark = importlib.util.module_from_spec(module)
    module.loader.exec_module(benchmark)
    if configure is not None:
        configure(benchmark)
    benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared / 'run-config.json').read_text()) | spec['overrides'], prepared)
    expected_threshold = 24576 if config['context_length'] == 32768 else config['context_length'] * 4 // 5
    if (config['minutes'] != 10 or config['max_tool_calls'] != 200 or config['max_turns'] != 800
            or config['competition_settings'] or config['agent_profile'] != 'mini-swe'
            or config['compaction_tokens'] != expected_threshold):
        raise ValueError('Preserve the requested10minute ADK/context/compaction/tool contract')
    original = benchmark.campaign
    def measured(selected, settings, directory, worker):
        if settings['serving_image_id'] != spec['image_id']:
            raise ValueError('Build changed the frozen serving image before measurement')
        write(args.output / 'campaign_location.json', dict(directory=str(directory), spec_sha256=sha(args.spec)))
        return observe_campaign(original, selected, settings, directory, worker, UUIDS)
    benchmark.campaign = measured
    write(args.output / 'provenance.json', dict(spec=spec, config=config,
        source_sha256=sha(Path(__file__)), scope='Original ADK campaign/task/runtime sources; external observations only.'))
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    benchmark.run(config, prepared, json.loads((prepared / 'selected-tasks.json').read_text()))
    location = json.loads((args.output / 'campaign_location.json').read_text())
    summary = json.loads((Path(location['directory']) / 'summary.json').read_text())
    write(args.output / 'completion.json', dict(completed=True, promoted=False, summary=summary,
        scope='Campaign completed; independent hardware/energy/work/quality coverage audit required.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
