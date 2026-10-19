"""Cached MTP4 concurrent native/CPU/native gate, then120s original SWE agents."""
import argparse
import hashlib
import json
from pathlib import Path
import threading

import inference_adk_31b_mtp4_cached_isolated_history as base
import inference_adk_31b_native_parallel as native

EXTENSION = 'inference_31b_mtp4_cpu_feedback.MTP4CPUFeedbackWitness'
PHASES = (('serial_before', True), ('isolated6', True), ('serial_after', True))
CONFIGURE, SCREEN = base.configure, base.screen
history = base.base.histories
mtp = base.base.mtp


def configure(benchmark, spec, cache):
    CONFIGURE(benchmark, spec, cache)
    normalize = benchmark.normalize
    def configured(config, prepared=None):
        value = normalize(config, prepared)
        args = value['vllm_extra_args']
        assert args[args.index('--worker-extension-cls')+1] == mtp.EXTENSION
        args[args.index('--worker-extension-cls')+1] = EXTENSION
        return value
    benchmark.normalize = configured


def feedback(port, enabled):
    reply = history.post(port, 'collective_rpc', dict(method='gemma31b_feedback_mode',
        kwargs=dict(enabled=enabled), timeout=60))
    rows = reply['results']
    assert len(rows) == 6 and {r['rank'] for r in rows} == set(range(6))
    assert all(r['enabled'] is enabled and r['handler'] == 'MTP4CPUFeedbackHandler'
        and r['pending_cpu_receives'] == 0 for r in rows)
    return rows


class PhasePost:
    def __init__(self, post, directory):
        self.post, self.directory = post, directory
        self.lock, self.selected_phase, self.changes = threading.Lock(), None, []

    def __call__(self, port, route, payload=None):
        if route == 'v1/completions':
            with self.lock:
                phase = json.loads((self.directory/'request_pipeline_mode.json').read_text())['phase']
                if phase != self.selected_phase:
                    enabled = phase == 'isolated6'
                    reply = self.post(port, 'collective_rpc', dict(method='gemma31b_feedback_mode',
                        kwargs=dict(enabled=enabled), timeout=60))
                    rows = reply['results']
                    assert len(rows) == 6 and {r['rank'] for r in rows} == set(range(6))
                    assert all(r['enabled'] is enabled and r['handler'] == 'MTP4CPUFeedbackHandler'
                        and r['pending_cpu_receives'] == 0 for r in rows)
                    self.changes.append(dict(phase=phase, results=rows))
                    (self.directory/'feedback_mode_changes.json').write_text(json.dumps(self.changes, indent=2)+'\n')
                    self.selected_phase = phase
        return self.post(port, route, payload)


def protocol(before, after):
    a, b = [{r['rank']:r['counts'] for r in rows} for rows in (before, after)]
    delta = lambda rank, key:b[rank][key]-a[rank][key]
    sent = delta(5, 'cpu_sent')
    assert sent > 0 and delta(5, 'cpu_drafts_sent') == sent
    assert delta(5, 'native_sent') == delta(5, 'native_drafts_sent') == 0
    for rank in range(5):
        assert delta(rank, 'native_received') == 0
        assert all(delta(rank, key) == sent for key in (
            'cpu_received', 'cpu_consumed', 'cpu_drafts_received', 'cpu_drafts_consumed'))
    return dict(verified=True, transfers=sent, messages_per_transfer=3,
        all_five_receivers_consumed_sample_count_and_draft_messages=True)


def cache_snapshot(directory, folder, edge, spec):
    records = []
    for row in base.cache.seed_rows(spec):
        data = (directory/row['relative']).read_bytes()
        records.append(dict(relative=row['relative'], sha256=hashlib.sha256(data).hexdigest(),
            original_text=data.decode(), value=json.loads(data)))
    (folder/('cache_'+edge+'.json')).write_text(json.dumps(records, indent=2)+'\n')


def screen(selected, config, directory, worker, *, clock, spec):
    began = clock()
    post = history.post
    phases = PhasePost(post, directory)
    history.post = phases
    try:
        frozen = SCREEN(selected, config, directory, worker, clock=clock, spec=spec)
    finally:
        history.post = post
    assert [r['phase'] for r in phases.changes] == [p for p, _ in PHASES]
    frozen['CPU_transport_protocol'] = protocol(phases.changes[1]['results'], phases.changes[2]['results'])
    frozen['scope'] += ' All three phases use six concurrent singleton requests; historical serial filenames remain. Only CPU transport changes in the middle phase.'
    (directory/'natural_pipeline/summary.json').write_text(json.dumps(frozen, indent=2)+'\n')
    folder = directory/'native_mtp4_cpu'
    folder.mkdir()
    temporary = directory/'request_pipeline_mode.tmp'
    temporary.write_text(json.dumps(dict(phase='MTP4_CPU_native_ADK6', isolated=True, token_budget=1024)))
    temporary.replace(directory/'request_pipeline_mode.json')
    def witness(edge):
        mode = feedback(config['port'], True)
        runtime = post(config['port'], 'collective_rpc', dict(method='gemma31b_mtp_witness',
            timeout=30, kwargs=dict(reset=edge == 'before')))
        mtp.validate_runtime(runtime['results'], after=edge == 'after')
        placement = post(config['port'], 'collective_rpc', dict(method='gemma31b_partition_witness', timeout=30))
        history.policy.verify_policy(placement['results'])
        history.partition.verify_placement(placement['results'], spec['pp_layer_partition'])
        (folder/(edge+'_runtime.json')).write_text(json.dumps(runtime, indent=2)+'\n')
        (folder/(edge+'_placement.json')).write_text(json.dumps(placement, indent=2)+'\n')
        (folder/(edge+'_feedback.json')).write_text(json.dumps(mode, indent=2)+'\n')
        with history.urlopen(f'http://127.0.0.1:{config["port"]}/metrics', timeout=20) as response:
            raw = response.read().decode()
        metrics = history.parse_metrics(raw)
        preempt = [v for k, v in metrics.items() if k.startswith('vllm:num_preemptions_total{')]
        assert preempt and all(v == 0 for v in preempt)
        (folder/(edge+'.metrics.json')).write_text(json.dumps(dict(raw=raw, metrics=metrics), indent=2)+'\n')
        return mode
    before = witness('before')
    cache_snapshot(directory, folder, 'before', spec)
    result = native.campaign(selected, config, directory, worker, clock=clock)
    after = witness('after')
    cache_snapshot(directory, folder, 'after', spec)
    actor_protocol = protocol(before, after)
    history.wait_for_board_tail(directory/'performance/boards.csv', result['measured_end_monotonic'], spec['serving_gpu_uuids'])
    result.update(initialization_and_native_MTP_proof_passed=True, native_MTP4_runtime_verified=True,
        public_canary=frozen['public_canary'], frozen_history_screen=frozen,
        native_measured_seconds=result['measured_end_monotonic']-result['measured_start_monotonic'],
        CPU_transport_protocol=actor_protocol, measured_minutes=(clock()-began)/60,
        scope='Original8public/repeat plus18frozen concurrent native/CPU/native replies must pass before120s '
              'original six-agent SWE. Same cacheA130/QAT/BF16/nativeMTP4/standard verifier and singleton1K '
              'scheduler. Only feedback transport changes; real native sampler/proposal/verification and '
              'all three payloads stay. Draft/rejected work gets no usefulFLOPs. No full1501/taskquality/'
              '600s/>50% or matched whole-job improvement qualification from this diagnostic.')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    before = base.configure, base.screen, history.PHASES
    base.configure, base.screen, history.PHASES = configure, screen, PHASES
    try: return base.run(args, spec)
    finally: base.configure, base.screen, history.PHASES = before


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
