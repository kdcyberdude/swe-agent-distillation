"""Default-off CPU-only exact-layout build and bounded mapping screen."""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-native-packed-backward-resume-20261008-host-layout-'
spec = importlib.util.spec_from_file_location('native_layout_data_cache', HERE / (PREFIX + 'cache-v1.py'))
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def memory_envelope(output, index, phase, checkpoint, **context):
    """Read-only process VM/map witness outside the timed ABBA body."""
    values = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.split(':',1)[0] in ('VmSize','VmRSS','VmHWM','VmPeak'):
            key, value, unit = line.split(); cache.require(unit == 'kB', 'Linux status byte unit')
            values[key[:-1]+'_bytes'] = int(value)*1024
    maps = Path('/proc/self/maps').read_text()
    entries = [line.split(None,5) for line in maps.splitlines()]
    spans = [(int(row[0].split('-')[1],16)-int(row[0].split('-')[0],16),row) for row in entries]
    stem = 'memory-envelope-'+str(index)+'-'+phase
    map_path = output/(stem+'.maps.txt')
    with map_path.open('x') as stream: stream.write(maps)
    record = {'schema':'read_only_CPU_process_memory_envelope_v3','phase':phase,'context':context,
        'proc_status':values,'proc_maps_entries':len(entries),'proc_maps_virtual_span_bytes':sum(size for size,row in spans),
        'checkpoint_mappings':[{'span_bytes':size,'native_map_fields':row} for size,row in spans if len(row)==6 and row[5]==checkpoint],
        'maps_artifact':{'path':str(map_path),'sha256':cache.sha(map_path)},'actual_RLIMIT_AS':list(resource.getrlimit(resource.RLIMIT_AS))}
    path = output/(stem+'.json'); write(path,record)
    return {'path':str(path),'sha256':cache.sha(path)}


def admission(path, phase):
    prep_path = HERE / (PREFIX + phase + '-preparation-v3.json')
    cache.require(Path(path).resolve() == HERE / (PREFIX + phase + '-admitted-plan-v3.json'), 'Exact CPU plan path')
    prep, plan = cache.read(prep_path), cache.read(path)
    cache.require(prep['default_off'] is True and prep['dispatch_allowed'] is False
                  and plan['default_off'] is False and plan['dispatch_allowed'] is True
                  and set(plan) - set(prep) == {'root_source_admission'}, 'Root CPU admission only')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'source_sha256', 'subset_gate'):
            cache.require(plan[key] == value, 'Protected CPU build contract: ' + key)
    review = plan['root_source_admission']
    cache.require(set(review) == {'path', 'sha256'} and cache.sha(review['path']) == review['sha256'], 'Root CPU source/policy review pin')
    closure = {**prep['source_sha256'], str(prep_path): cache.sha(prep_path), review['path']: review['sha256']}
    if phase == 'full':
        gate = plan['subset_gate']
        cache.require(set(gate) == {'path', 'sha256'} and gate['path'] == prep['expected_subset_result']
                      and cache.sha(gate['path']) == gate['sha256'], 'Earned exact subset operation result')
        value = cache.read(gate['path'])
        cache.require(value['status'] == 'CPU_LAYOUT_SUBSET_BYTES_MAPPING_AND_ABBA_ASSESSED'
                      and value['next_full_build_decision'] == 'MERITED'
                      and value['all_native_layout_bytes_shapes_strides_exact'] is True
                      and value['mapping_and_exception_gates_passed'] is True, 'Subset bytes/lifetime/performance gate before full build')
        closure[gate['path']] = gate['sha256']
    else:
        cache.require(plan['subset_gate'] is prep['subset_gate'] is None, 'Subset-only initial screen')
    cache.require(plan['source_sha256'] == closure, 'Exact source/policy/earned subset closure')
    for name, digest in closure.items():
        cache.require(cache.sha(name) == digest, 'Actual frozen CPU source: ' + name)
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--phase', choices=('screen', 'full'))
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0}')
        return
    cache.require(args.plan and args.phase and args.output, 'Explicit CPU phase/plan/output')
    plan = admission(args.plan, args.phase)
    budget = plan['budget']
    root = HERE.parents[2]
    job = root / 'benchmarks/results/training_perf/gpu_queue/jobs' / plan['queue_template']['label']
    cache.require(args.output.resolve() == job / 'worker', 'Actual append-only queued CPU output')
    started = time.monotonic()
    while not (job / 'launch.json').exists() and time.monotonic() - started < 3:
        time.sleep(.02)
    launch, mf = cache.read(job / 'launch.json'), cache.read(job / 'job.json')
    closure = {**plan['source_sha256'], str(args.plan.resolve()): cache.sha(args.plan)}
    expected = {**plan['queue_template'], 'default_off': False, 'source_sha256': closure}
    command = [x.replace('{output}', str(job / 'worker')) for x in expected['command']]
    cache.require(mf == expected and mf['gpus'] == launch['gpus'] == []
                  and launch['source_sha256'] == closure and launch['job_sha256'] == cache.sha(job / 'job.json')
                  and launch['command'] == command, 'Exact root-admitted CPU queue manifest and launch')
    for name, digest in closure.items():
        cache.require(cache.sha(job / 'sources' / digest) == digest, 'Actual archived CPU implementation/source')
    cache.require(sorted(os.sched_getaffinity(0)) == launch['cores'] and len(launch['cores']) == 4
                  and os.environ['CUDA_VISIBLE_DEVICES'] == ''
                  and all(os.environ[k] == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
                  'Allocated four CPU cores/math4/empty CUDA')
    cache.require(Path(plan['expected_result']) == args.output / 'result.json', 'Append-only actual result')
    args.output.mkdir(exist_ok=False)
    write(args.output / 'pre-framework-startup.json', {'plan_sha256': cache.sha(args.plan),
          'source_sha256': closure, 'queue_launch_sha256': cache.sha(job / 'launch.json'),
          'actual_affinity': launch['cores'], 'framework_imports': 0, 'GPU_calls': 0})
    resource.setrlimit(resource.RLIMIT_AS, (budget['AS_bytes'], budget['AS_bytes']))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Bounded CPU layout build/screen')))
    signal.alarm(budget['worker_seconds'])
    began = time.monotonic()
    result = {'schema': 'actual_native_CPU_layout_build_and_mapping_v1', 'status': 'FAILED',
              'plan_sha256': cache.sha(args.plan), 'source_sha256': plan['source_sha256'], 'phase': args.phase}
    native = None
    envelopes = []
    try:
        envelopes.append(memory_envelope(args.output,len(envelopes),"before-framework",plan["checkpoint_identity"]["path"]))
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        envelopes.append(memory_envelope(args.output,len(envelopes),"after-framework-imports",plan["checkpoint_identity"]["path"]))
        native_spec = importlib.util.spec_from_file_location('actual_original_native_CPU_layout', plan['native_source'])
        native = importlib.util.module_from_spec(native_spec)
        native_spec.loader.exec_module(native)
        cache.require(cache.sha(native.__file__) == cache.NATIVE_SHA and not torch.cuda.is_initialized(), 'Original CPU routine without GPU initialization')
        checkpoint = plan['checkpoint_identity']
        items, digest = cache.header(checkpoint['path'])
        cache.require(cache.stat(checkpoint['path']) == checkpoint['stat'] and digest == checkpoint['header_sha256'], 'Original checkpoint current stat/header')
        data_checkpoint = dict(checkpoint)
        data_checkpoint['full_sha256'] = cache.full_checkpoint_receipt(plan['checkpoint_full_identity_receipt'], checkpoint) if args.phase == 'full' else None
        native.disable_native_marlin_cpu_mirror()
        native.enable_native_marlin_cpu_input_layout_cache()
        original_layout = native._cpu_input_layout
        data_dir = Path(plan['derived_directory'])
        data_dir.mkdir(parents=True, exist_ok=False)
        disk_before = os.statvfs(data_dir)

        def tensor_witness(value):
            return {'dtype': str(value.dtype), 'shape': list(value.shape), 'stride': list(value.stride()),
                    'sha256': hashlib.sha256(memoryview(value.view(torch.uint8).reshape(-1).numpy())).hexdigest()}

        def native_spec_for(layer, group):
            return {'path': checkpoint['path'], 'layer': layer, 'group_stems': tuple(group['group_stems']),
                    'group_shape': tuple(group['group_shape']), 'checkpoint_stat': tuple(checkpoint['stat'])}

        def build_layer(layer):
            records, tensors = [], {}
            for index, group in enumerate(cache.geometry(items, layer)):
                envelopes.append(memory_envelope(args.output,len(envelopes),"before-native-safe-open",checkpoint["path"],layer=layer,group_index=index))
                pair = original_layout(native_spec_for(layer, group))
                row = dict(group)
                for name, tensor in zip(('q', 'scales'), pair):
                    key = 'group' + str(index) + '.' + name
                    row[name] = {'key': key, **tensor_witness(tensor)}
                    tensors[key] = tensor
                records.append(row)
            path = data_dir / ('layer' + str(layer) + '.safetensors')
            cache.require(not path.exists(), 'Append-only new derived layer')
            save_file(tensors, str(path), metadata={'native_source_sha256': cache.NATIVE_SHA, 'derivation': 'original_cpu_input_layout'})
            path.chmod(0o444)
            with safe_open(path, framework='pt', device='cpu') as reader:
                for row in records:
                    for name in ('q', 'scales'):
                        actual = tensor_witness(reader.get_tensor(row[name]['key']))
                        cache.require(actual == {k: v for k, v in row[name].items() if k != 'key'},
                                      'Actual native and mapped payload dtype/shape/stride/full-byte witness')
            payload = sum(g['payload_bytes'] for g in records)
            return {'layer': layer, 'payload_bytes': payload, 'groups': records,
                    'artifact': {'path': str(path), 'stat': cache.stat(path), 'sha256': cache.sha(path),
                                 'header_sha256': cache.header(path)[1]}}

        layers = [build_layer(layer) for layer in plan['layers']]
        native.clear_native_marlin_caches()
        cache.require(sum(row['artifact']['stat'][2] for row in layers) < budget['disk_bytes'], 'Declared derived-data disk cap')
        manifest = {'schema': 'native_original_CPU_layout_derived_data_v1', 'scope': 'FULL240' if args.phase == 'full' else 'SUBSET8',
                    'native_source_sha256': cache.NATIVE_SHA, 'checkpoint_identity': data_checkpoint,
                    'checkpoint_full_identity_receipt': plan['checkpoint_full_identity_receipt'] if args.phase == 'full' else None,
                    'derivation_plan_sha256': result['plan_sha256'], 'layers': layers,
                    'all_native_layout_bytes_shapes_strides_exact': True,
                    'source_files_separate_from_immutable_derived_data': True,
                    'disk_provenance': {'directory': str(data_dir), 'device': data_dir.stat().st_dev,
                        'available_bytes_before': disk_before.f_bavail * disk_before.f_frsize},
                    'derived_data_policy': plan['derived_data_policy']}
        manifest_path = data_dir / 'manifest.json'
        write(manifest_path, manifest)
        manifest_path.chmod(0o444)
        manifest_sha = cache.sha(manifest_path)
        validation = cache.validate_data(manifest_path, manifest_sha)
        result.update(data_manifest={'path': str(manifest_path), 'sha256': manifest_sha},
                      derived_payload_bytes=sum(r['payload_bytes'] for r in layers), native_group_witnesses=4 * len(layers),
                      all_native_layout_bytes_shapes_strides_exact=True,
                      original_checkpoint_full_hash_reused=args.phase == 'full',
                      data_validation=validation, build_and_validation_seconds=time.monotonic() - began)
        if args.phase == 'screen':
            specs = {r['layer']: [native_spec_for(r['layer'], g) for g in r['groups']] for r in layers}
            first, last = plan['layers']
            intervals = []
            for arm in ('control', 'candidate', 'candidate', 'control'):
                native.clear_native_marlin_caches()
                started = time.monotonic()
                if arm == 'candidate':
                    with cache.mapped_input_layout_cache(native, manifest_path, manifest_sha, validation) as stats:
                        for layer in (first, last, last, first):
                            for s in specs[layer]:
                                native._cpu_input_layout(s)
                    cache.require(stats['methods_restored'] and stats['CPU_cache_empty']
                                  and stats['all_mapping_owners_released'] and stats['versions_unchanged'], 'Actual mapped lifecycle restoration')
                else:
                    for layer in (first, last, last, first):
                        for s in specs[layer]:
                            original_layout(s)
                    native.clear_native_marlin_caches()
                    stats = None
                intervals.append({'arm': arm, 'seconds': time.monotonic() - started, 'stats': stats})
            negative = []
            for case in ('exception', 'external_alias', 'version'):
                native.clear_native_marlin_caches()
                alias = None
                try:
                    with cache.mapped_input_layout_cache(native, manifest_path, manifest_sha, validation) as stats:
                        if case == 'exception':
                            native._cpu_input_layout(specs[first][0])
                            raise RuntimeError('Declared injected CPU screen exception')
                        pair = native._cpu_input_layout(specs[first][0])
                        alias = pair[0].detach() if case == 'external_alias' else pair[0]
                        del pair
                        if case == 'version':
                            alias.transpose_(0, 1)  # Metadata only: never write mapped payload bytes.
                            native._cpu_input_layout(specs[first][0])
                        else:
                            native._cpu_input_layout(specs[last][0])
                except RuntimeError as error:
                    expected = {'exception': 'Declared injected', 'external_alias': 'Outstanding tensor/storage alias',
                                'version': 'Immutable CPU layout cache-hit versions'}[case]
                    cache.require(expected in str(error) and stats['methods_restored'] and stats['CPU_cache_empty'], 'Actual rejected mapping/metadata exception')
                    negative.append({'case': case, 'rejected': str(error), 'methods_restored': True,
                                     'live_alias_never_forcibly_unmapped': case != 'exception'})
                else:
                    raise RuntimeError('Failed negative mapping gate: ' + case)
                alias = None
                gc.collect()
                cache.require(not any(r['artifact']['path'] in Path('/proc/self/maps').read_text() for r in layers), 'Actual no derived maps after caller releases aliases')
            validation_after = cache.validate_data(manifest_path, manifest_sha)
            cache.require(validation_after == validation, 'Readonly derived bytes unchanged after all negative tests')
            means = {arm: sum(r['seconds'] for r in intervals if r['arm'] == arm) / 2 for arm in ('control', 'candidate')}
            ratio = means['candidate'] / means['control']
            result.update(status='CPU_LAYOUT_SUBSET_BYTES_MAPPING_AND_ABBA_ASSESSED', ABBA=intervals,
                          negative_mapping_gates=negative, mean_lifecycle_seconds=means,
                          candidate_control_ratio=ratio, mapping_and_exception_gates_passed=True,
                          next_full_build_decision='MERITED' if ratio < 1 else 'HOLD_SLOWER_MAPPING_POLICY')
        else:
            cache.require(len(layers) == 60 and result['native_group_witnesses'] == 240
                          and result['derived_payload_bytes'] == 16535715840, 'Actual complete240 original native group witnesses')
            result['status'] = 'FULL240_NATIVE_CPU_LAYOUT_BYTES_AND_DERIVATION_BUILT'
    except BaseException as error:
        result['failure'] = type(error).__name__ + ': ' + str(error)
        import traceback
        result['failure_traceback'] = traceback.format_exc()
        envelopes.append(memory_envelope(args.output,len(envelopes),"exception",plan["checkpoint_identity"]["path"]))
    finally:
        if native is not None:
            native.clear_native_marlin_caches()
    rss = int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:'))) * 1024
    result['memory_envelopes'] = envelopes
    result.update(resources={'CPU_affinity': sorted(os.sched_getaffinity(0)), 'math_threads': 4,
                  'AS_bytes': budget['AS_bytes'], 'actual_VmHWM_bytes': rss, 'RSS_cap_bytes': budget['host_RAM_bytes'],
                  'seconds': time.monotonic() - began, 'GPU_calls': 0},
                  numerical_or_training_quality_qualified=False, automatic_promotion=False)
    if rss > budget['host_RAM_bytes']:
        result.update(status='FAILED', failure='Actual CPU RSS cap exceeded')
    result_path = args.output / 'result.json'
    write(result_path, result)
    print(json.dumps({'status': result['status'], 'result': str(result_path), 'sha256': cache.sha(result_path),
                      'candidate_control_ratio': result.get('candidate_control_ratio'), 'failure': result.get('failure'),
                      'resources': result['resources']}))
    if result['status'] == 'FAILED':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
