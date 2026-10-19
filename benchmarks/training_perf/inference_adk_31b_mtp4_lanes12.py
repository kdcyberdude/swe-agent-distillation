"""Original cached public/frozen gates, then120s native twelve-lane SWE."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import inference_adk_31b_mtp4_cached_isolated_history as base
import inference_adk_31b_native_parallel as native
from inference_adk_power_tail import wait_for_board_tail

CONFIGURE, SCREEN = base.configure, base.screen
history, mtp = base.base.histories, base.base.mtp
SCHEDULER = 'inference_31b_mtp4_lanes12.TwelveLaneScheduler'
EXTENSION = 'inference_31b_mtp4_lanes12.TwelveLaneWitness'


def configure(benchmark, spec, cache):
    CONFIGURE(benchmark, spec, cache)
    normalize, docker = benchmark.normalize, benchmark.docker_command
    def configured(config, prepared=None):
        value = normalize(config, prepared)
        args = value['vllm_extra_args']
        for flag, old, new in (('--max-num-seqs', '6', '12'),
                ('--scheduler-cls', base.base.SCHEDULER, SCHEDULER), ('--worker-extension-cls', mtp.EXTENSION, EXTENSION)):
            index = args.index(flag)+1
            assert args[index] == old
            args[index] = new
        assert '--max-num-scheduled-tokens' not in args
        args += ['--max-num-scheduled-tokens', '1024']
        return value
    def mounted(config, prepared, directory, name):
        command = docker(config, prepared, directory, name)
        grouped = {'Gemma4Model': [], 'Gemma4MTP': []}
        for row in base.cache.seed_rows(spec):
            parts = Path(row['relative']).parts
            group = 'Gemma4MTP' if parts[4].startswith('5fae2126') else 'Gemma4Model'
            grouped[group].append(dict(relative=str(Path(*parts[-2:])), value=row['value']))
        assert {k: len(v) for k, v in grouped.items()} == {'Gemma4Model': 125, 'Gemma4MTP': 5}
        data = (json.dumps(grouped, indent=2)+'\n').encode()
        (directory/'kernel_choice_input.json').write_bytes(data)
        command[2:2] = ['-e', 'GEMMA31B_KERNEL_CHOICE_INPUT_SHA256='+hashlib.sha256(data).hexdigest()]
        return command
    benchmark.normalize, benchmark.docker_command = configured, mounted


def twelve_lane_pool(max_workers):
    assert max_workers == 6
    return ThreadPoolExecutor(max_workers=12)


def campaign(selected, config, directory, worker, *, clock):
    # Reuse the original task/deadline/record logic with twelve submitted lanes.
    # This wrapper replaces only its executor and range lookup in a private
    # function namespace; the pinned original module remains unchanged.
    import types
    namespace = native.campaign.__globals__.copy()
    namespace['ThreadPoolExecutor'] = twelve_lane_pool
    namespace['range'] = lambda n: range(12) if n == 6 else range(n)
    function = types.FunctionType(native.campaign.__code__, namespace, native.campaign.__name__, native.campaign.__defaults__, native.campaign.__closure__)
    result = function(selected, config, directory, worker, clock=clock)
    result['actor_lanes'] = 12
    result['scope'] = result['scope'].replace('six-lane', 'twelve-lane')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def choices(directory, edge):
    expected = json.loads((directory/'kernel_choice_input.json').read_text())
    records = []
    normalized = lambda v: {k: x for k, x in v.items() if k not in ('time_taken_ms', 'triton_cache_hash')}
    seeds = list((directory/'kernel_choice_seeds').glob('*.json'))
    assert {json.loads(p.read_text())['model'] for p in seeds} == set(expected)
    for path in seeds:
        row = json.loads(path.read_text())
        relative = Path(row['cache']).relative_to('/kaggle/working')
        root = directory/relative
        for entry in expected[row['model']]:
            source = root/entry['relative']
            value = json.loads(source.read_text())
            records.append(dict(path=str(source.relative_to(directory)), value=value,
                selected_config_matches=normalized(value) == normalized(entry['value'])))
    (directory/f'kernel_choices_{edge}.json').write_text(json.dumps(records, indent=2)+'\n')
    assert records and all(r['selected_config_matches'] for r in records)


def screen(selected, config, directory, worker, *, clock, spec):
    began = clock()
    frozen = SCREEN(selected, config, directory, worker, clock=clock, spec=spec)
    source = Path(spec['cache_pinned_frozen_reference'])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == spec['cache_pinned_frozen_reference_sha256']
    reference = json.loads(source.read_text())['responses']
    current = json.loads((directory/'natural_pipeline/serial_before.json').read_text())['responses']
    history.frozen_match(reference, current)
    choices(directory, 'before_actors')
    folder = directory/'native_mtp4_lanes12'
    folder.mkdir()
    def witness(edge):
        placement = history.post(config['port'], 'collective_rpc', dict(method='gemma31b_partition_witness', timeout=30))
        history.policy.verify_policy(placement['results'])
        history.partition.verify_placement(placement['results'], spec['pp_layer_partition'])
        (folder/(edge+'_placement.json')).write_text(json.dumps(placement, indent=2)+'\n')
        memory = history.post(config['port'], 'collective_rpc', dict(method='gemma31b_KV_witness', timeout=30))
        assert len(memory['results']) == 6 and all(r['max_requests'] == 12 and r['capacity'] == 2048
            and r['max_in_flight_tokens'] == 14336 and not r['hybrid_disabled'] for r in memory['results'])
        (folder/(edge+'_KV.json')).write_text(json.dumps(memory, indent=2)+'\n')
        runtime = history.post(config['port'], 'collective_rpc', dict(method='gemma31b_mtp_witness', timeout=30,
            kwargs=dict(reset=edge == 'before')))
        mtp.validate_runtime(runtime['results'], after=edge == 'after')
        (folder/(edge+'_runtime.json')).write_text(json.dumps(runtime, indent=2)+'\n')
        with history.urlopen(f'http://127.0.0.1:{config["port"]}/metrics', timeout=20) as response:
            raw = response.read().decode()
        metrics = history.parse_metrics(raw)
        preemptions = [v for k, v in metrics.items() if k.startswith('vllm:num_preemptions_total{')]
        assert preemptions and all(v == 0 for v in preemptions)
        (folder/(edge+'.metrics.json')).write_text(json.dumps(dict(raw=raw, metrics=metrics), indent=2)+'\n')
    mode = directory/'request_pipeline_mode.tmp'
    mode.write_text(json.dumps(dict(phase='MTP4_native_ADK12', isolated=True, token_budget=1024)))
    mode.replace(directory/'request_pipeline_mode.json')
    witness('before')
    result = campaign(selected, config, directory, worker, clock=clock)
    witness('after')
    choices(directory, 'after_actors')
    end = clock()
    wait_for_board_tail(directory/'performance/boards.csv', end, spec['serving_gpu_uuids'])
    result.update(initialization_and_native_MTP_proof_passed=True, frozen_gate=frozen,
        native_MTP4_runtime_verified=True, measured_minutes=(end-began)/60,
        native_measured_seconds=result['measured_end_monotonic']-result['measured_start_monotonic'],
        cache_pinned_cross_configuration_frozen_gate_passed=True,
        scope=result['scope']+' Native1K dispatch/2K compile capacity/12slots, unchanged singleton arithmetic. '
            'Original8+18gates plus exact retained cacheA frozen-reference comparisons precede actors. '
            'Native cache content/config hashes and KV admission remain binding; no full quality or600s claim.')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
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
