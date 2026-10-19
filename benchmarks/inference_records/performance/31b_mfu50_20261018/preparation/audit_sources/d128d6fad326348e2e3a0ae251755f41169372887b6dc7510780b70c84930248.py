"""Bounded MTP4 decode trace with original26-reply and retained-reference gates."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_mtp4_lanes12 as base
from inference_adk_31b_cast_decode_profile import CapturePost
from inference_adk_31b_decode_trace import PROFILER, wrap_docker, wait_for_exports
from inference_adk_request_screen import sha

CONFIGURE = base.configure
EXTENSION = 'inference_31b_mtp4_profile_worker.MTP4ProfileWitness'


def configure(benchmark, spec, cache):
    CONFIGURE(benchmark, spec, cache)
    normalize, docker = benchmark.normalize, benchmark.docker_command
    def configured(config, prepared=None):
        value = normalize(config, prepared)
        args = value['vllm_extra_args']
        index = args.index('--worker-extension-cls')+1
        assert args[index] == base.EXTENSION
        args[index] = EXTENSION
        args += ['--profiler-config', json.dumps(PROFILER)]
        return value
    def mounted(config, prepared, directory, name):
        (directory/'cuda_trace').mkdir()
        return wrap_docker(docker(config, prepared, directory, name), spec['nsys_root'])
    benchmark.normalize, benchmark.docker_command = configured, mounted


def screen(selected, config, directory, worker, *, clock, spec):
    original = base.history.post
    capture = CapturePost(original, directory)
    base.history.post = capture
    try:
        result = base.SCREEN(selected, config, directory, worker, clock=clock, spec=spec)
    finally:
        base.history.post = original
    reference = Path(spec['cache_pinned_frozen_reference'])
    assert sha(reference) == spec['cache_pinned_frozen_reference_sha256']
    base.history.frozen_match(json.loads(reference.read_text())['responses'],
        json.loads((directory/'natural_pipeline/serial_before.json').read_text())['responses'])
    base.choices(directory, 'after_profile')
    assert capture.started and capture.stopped
    witness = original(config['port'], 'collective_rpc', dict(method='gemma31b_profile_witness', timeout=30))
    assert len(witness['results']) == 6 and all(r['target_logits_delegates'] and r['assistant_logits_delegates']
        and r['propose_delegates'] and not r['tensor_outputs_copied_or_modified'] for r in witness['results'])
    (directory/'cuda_trace/observer_witness.json').write_text(json.dumps(witness, indent=2)+'\n')
    exported = wait_for_exports(directory/'cuda_trace')
    result.update(CUDA_trace_export=exported, profiled_timing_is_diagnostic=True,
        cache_pinned_cross_configuration_frozen_gate_passed=True, ADK_actor_executed=False,
        scope='Original8public/repeat and18frozen real SWE histories plus6retained crossconfiguration '
            'comparisons on the qualified waiting-first/nativeMTP4 singleton policy. One native '
            'CUDA capture delays256 worker iterations then captures atmost32; actual NVTX/API '
            'joins must establish target-query/head/proposal coverage. NVTX-only wrappers '
            'delegate original head/proposal methods without tensor changes. No native actor '
            'campaign, performance gain, full quality, task quality or600s qualification.')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    assert sha(Path(spec['nsys_root'])/'bin/nsys') == spec['nsys_launcher_sha256']
    before = base.configure, base.screen
    base.configure, base.screen = configure, screen
    try:
        return base.run(args, spec)
    finally:
        base.configure, base.screen = before


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
