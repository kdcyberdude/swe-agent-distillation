"""Same-engine serial native/CPU/native feedback with original frozen replies."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_natural_pipeline as base

EXTENSION = 'inference_31b_cpu_feedback.CPUFeedbackWitness'
PHASES = (('serial_before', False), ('isolated6', False), ('serial_after', False))
NATIVE_CONFIGURE, NATIVE_SCREEN = base.configure, base.screen


def configure(benchmark, spec, cache):
    NATIVE_CONFIGURE(benchmark, spec, cache)
    normalize = benchmark.normalize
    def configured(config, prepared=None):
        value = normalize(config, prepared)
        args = value['vllm_extra_args']
        args[args.index('--worker-extension-cls') + 1] = EXTENSION
        return value
    benchmark.normalize = configured


def screen(*args, **kwargs):
    directory = args[2]
    native_post = base.post
    selected_phase = None
    changes = []
    def post(port, endpoint, payload):
        nonlocal selected_phase
        if endpoint == 'v1/completions':
            phase = json.loads((directory/'request_pipeline_mode.json').read_text())['phase']
            if phase != selected_phase:
                enabled = phase == 'isolated6'
                result = native_post(port, 'collective_rpc', dict(method='gemma31b_feedback_mode',
                    kwargs=dict(enabled=enabled), timeout=60))
                rows = result['results']
                assert len(rows) == 6 and {r['rank'] for r in rows} == set(range(6))
                assert all(r['enabled'] is enabled and r['pending_cpu_receives'] == 0 for r in rows)
                changes.append(dict(phase=phase, results=rows))
                (directory/'feedback_mode_changes.json').write_text(json.dumps(changes, indent=2)+'\n')
                selected_phase = phase
        return native_post(port, endpoint, payload)
    base.post = post
    try:
        result = NATIVE_SCREEN(*args, **kwargs)
    finally:
        base.post = native_post
    assert [r['phase'] for r in changes] == [p for p, _ in PHASES]
    counts = changes[-1]['results']
    sent = [r for r in counts if r['rank'] == 5][0]['counts']['cpu_sent']
    assert sent > 0 and all(r['counts']['cpu_received'] == r['counts']['cpu_consumed'] == sent
                           for r in counts if r['rank'] != 5)
    result.update(scope='Serial native/CPU/native feedback;18 original natural SWE replay responses, '
        'unchanged greedy42/2048/token/text/finish/top5/5e-4, identical singleton1K geometry. '
        'No concurrent actor, task-quality, useful32K or sustained600s qualification.',
        cpu_feedback_messages_per_receiver=2*sent, actual_feedback_counts_verified=True)
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    module = Path(spec['cpu_feedback_module'])
    if module.parent != Path(spec['scheduler_module']).parent or base.sha(module) != spec['cpu_feedback_module_sha256']:
        raise ValueError('Private feedback transport source changed')
    old = base.configure, base.screen, base.PHASES
    base.configure, base.screen, base.PHASES = configure, screen, PHASES
    try:
        return base.run(args, spec)
    finally:
        base.configure, base.screen, base.PHASES = old


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
