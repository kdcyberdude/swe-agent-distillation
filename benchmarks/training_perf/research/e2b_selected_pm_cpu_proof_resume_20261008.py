"""Stdlib source/rendezvous proof; no model, tensors, collector or GPU execution."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PLAN = HERE / 'e2b-selected-PM-resume-20261008-preparation-v1.json'
CONTROLLER = HERE / 'e2b_selected_pm_controller_resume_20261008.py'
RANK = HERE / 'e2b_selected_pm_rank_resume_20261008.py'


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    checks = []
    def check(value, name):
        if not value:
            raise AssertionError(name)
        checks.append(name)
    def rejects(call, name):
        try:
            call()
        except (ValueError, RuntimeError):
            checks.append(name)
            return
        raise AssertionError(name + ' did not reject')
    controller, rank = module(CONTROLLER, '_selected_PM_CPU_controller'), module(RANK, '_selected_PM_CPU_rank')
    plan = json.loads(PLAN.read_text())
    check('torch' not in sys.modules, 'source imports have zero Torch/GPU context')
    for entry in (CONTROLLER, RANK):
        result = subprocess.run([sys.executable, str(entry)], check=True, capture_output=True, text=True)
        value = json.loads(result.stdout)
        check(value['status'] == 'prepared_only' and value['GPU_calls'] == value['PM_calls'] == 0,
              entry.stem + ': default-off no plan/output/framework/device')
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / 'never'
        result = subprocess.run([sys.executable, str(CONTROLLER), '--plan', str(PLAN), '--output', str(output), '--run'],
                                capture_output=True, text=True)
        check(result.returncode != 0 and 'requires root admission' in result.stderr and not output.exists(),
              'held controller rejects before affinity/source closure/framework/device/output')
    original = controller.BASE.read_text()
    source = controller.controller_source()
    check(hashlib.sha256(source.encode()).hexdigest() == plan['controller_source_fork_sha256'], 'exact controller fork SHA')
    restored = source
    for before, after in reversed(controller.PATCHES):
        check(restored.count(after) == 1, 'unique controller inverse seam ' + str(len(checks)))
        restored = restored.replace(after, before, 1)
    check(restored == original and ast.dump(ast.parse(restored), include_attributes=False)
          == ast.dump(ast.parse(original), include_attributes=False), 'controller exact byte/AST inverse to sealed original')
    helper_names = ['inherited_leases', 'owner_gate', 'collector_gate', 'process_usage', 'reap', 'stop',
                    'child_caps', 'resource_gate', 'rank_records', 'descendant', 'stop_rank_groups', 'read_rows']
    original_nodes = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(original).body if isinstance(n, ast.FunctionDef)}
    fork_nodes = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    check(all(original_nodes[name] == fork_nodes[name] for name in helper_names),
          'all lease/owner/collector stopped-image/resource/drain/cleanup functions AST unchanged')
    check('"--nproc-per-node=6", "--",' in source and 'str(RANK_WRAPPER), "--run", "--worker-sha256"' in source,
          'torchrun separator and rank default-off run flag explicit')
    sft_source = Path(plan['sft_worker']).read_text()
    anchors, phases = rank.boundary_lines(sft_source), rank.phase_lines(sft_source)
    check(set(anchors) == {'start', 'stop'} and sorted(phases.values())
          == ['backward_end', 'backward_start', 'forward_end', 'forward_start'], 'actual original main energy anchors unique')
    check(plan['source_sha256'][str(CONTROLLER)] == controller.sha(CONTROLLER)
          and plan['source_sha256'][str(RANK)] == controller.sha(RANK), 'preparation worker pins exact')
    check(plan['resources']['max_ram_gib'] == 208 and plan['resources']['native_training_rss_gib_max']
          + plan['resources']['collection_rss_gib_max'] == 208 and plan['resources']['timeout_seconds'] == 180
          and plan['resources']['worker_timeout_seconds'] == 170, 'aggregate RAM/external/worker bounds unchanged')
    check(plan['PM']['profiler_setup_and_start_delta_bytes_max'] == 32 * 1024**2
          and not plan['PM']['binary_rebuilt'] and not plan['PM']['Kineto_enabled'], 'unchanged collector32MiB/no rebuild/no Kineto contract')
    rank_source = RANK.read_text()
    check(not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
          and n.func.attr in {'clone', 'register_hook', 'profiler', 'profile'} for n in ast.walk(ast.parse(rank_source))),
          'adapter has no tensor clone/backward hook/profiler calls')

    # The sealed controller parser executes default-off only. No leases or
    # nvidia-smi/NVML/collector are invoked by this original CPU parser path.
    previous = sys.argv
    try:
        namespace = {'__name__': '_selected_PM_CPU_controller_fork', '__file__': str(CONTROLLER),
                     '_selected_plan_path': PLAN, '_selected_controller_source_fork_sha256': plan['controller_source_fork_sha256']}
        exec(compile(source, str(controller.BASE) + ':selected_PM_controller_source_fork', 'exec'), namespace)
        sys.argv = [str(CONTROLLER), '--selected-gpu', '2', '--worker-sha256', plan['source_sha256'][plan['sft_worker']],
                    '--output', '/never-created-selected-PM-proof', '--', *plan['trainer_arguments']]
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            namespace['main']()
        value = json.loads(stdout.getvalue())
        check(value['status'] == 'prepared_only' and value['gpu_calls'] == 0 and value['selected_physical_gpu'] == 2,
              'actual fork original parser accepts E2B selected arguments default-off without devices')
    finally:
        sys.argv = previous

    synthetic = '''def main():
    rows = []
    energy, torch, dist = _energy, _torch, _dist
    for repetition in range(2):
        start = energy.snapshot()
        phase_energy = {"forward": [], "backward": []}
        phase_start = energy.snapshot()
        phase_energy["forward"].append(energy.interval(phase_start, energy.snapshot()))
        phase_start = energy.snapshot()
        phase_energy["backward"].append(energy.interval(phase_start, energy.snapshot()))
        stop = energy.snapshot()
        rows.append({"repetition": repetition, "start": start, "stop": stop, "phases": phase_energy})
    return rows
'''
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        worker_path = directory / 'synthetic-original-sft.py'
        worker_path.write_text(synthetic)
        class Energy:
            def __init__(self):
                self.returned = []
            def snapshot(self):
                value = {'monotonic_seconds': float(len(self.returned)), 'count': len(self.returned)}
                self.returned.append(value)
                return value
            def interval(self, before, after):
                check(before is self.returned[before['count']] and after is self.returned[after['count']],
                      'snapshot return object identity ' + str(len(checks)))
                return {'before': before['count'], 'after': after['count']}
        syncs, barriers = [], []
        torch = SimpleNamespace(cuda=SimpleNamespace(memory_allocated=lambda: 42, memory_reserved=lambda: 84,
                                synchronize=lambda: syncs.append('sync')))
        dist = SimpleNamespace(barrier=lambda: barriers.append('barrier'))
        def worker():
            value = SimpleNamespace(__file__=str(worker_path), BoardEnergy=Energy)
            scope = {'_energy': Energy(), '_torch': torch, '_dist': dist}
            exec(compile(synthetic, str(worker_path), 'exec'), scope)
            value.main = scope['main']
            value.energy = scope['_energy']
            return value
        native = worker()
        native_rows = native.main()
        config = {'token': 'stdlib-proof-only', 'repetition': 1, 'worker_sha256': controller.sha(worker_path),
                  'selected_plan_sha256': 'not-an-actual-capture-plan'}
        control = directory / 'control'
        control.mkdir()
        rank.write(control / 'release.json', {'token': config['token'], 'status': 'ready'})
        measured = worker()
        original_snapshot = measured.BoardEnergy.snapshot
        state, original_method = rank.install_boundaries(measured, config, control, 2, plan['uuids'])
        try:
            measured_rows = measured.main()
            check(measured_rows == native_rows and len(measured.energy.returned) == len(native.energy.returned) == 12,
                  'metadata-only boundary wrapper preserves exact warmup/update result and snapshot count')
            check(state['completed'] and not state['active'] and state['calls'] == 6,
                  'selected start/stop and exactly4 original phase snapshots observed once')
            check(syncs == ['sync'] and barriers == ['barrier'], 'only unchanged PM ready rendezvous sync/barrier added')
            ready = json.loads((control / 'rank2.ready.json').read_text())
            start = json.loads((control / 'rank2.start.json').read_text())
            stop = json.loads((control / 'rank2.stop.json').read_text())
            phases = [json.loads(v) for v in (control / 'rank2.phases.jsonl').read_text().splitlines()]
            check(ready['rank'] == 2 and ready['uuid'] == plan['uuids'][2] and ready['native_training_allocated_bytes'] == 42,
                  'selected actual rank/UUID/allocation metadata bound')
            check(start['energy_monotonic_seconds'] == 6 and stop['energy_monotonic_seconds'] == 11
                  and [v['event'] for v in phases] == ['forward_start', 'forward_end', 'backward_start', 'backward_end'],
                  'exact original source boundary order and scalar clock brackets retained')
            check(all(v['monotonic_before_ns'] <= v['monotonic_after_ns'] for v in [start, stop, *phases]),
                  'clock bracket scalar order finite and no phase interval extrapolation')
        finally:
            measured.BoardEnergy.snapshot = original_method
        check(measured.BoardEnergy.snapshot is original_snapshot, 'original BoardEnergy method identity restored')
        # Mismatched release is rejected before any selected original snapshot.
        bad = directory / 'bad-control';bad.mkdir()
        rank.write(bad / 'release.json', {'token': 'wrong-token', 'status': 'ready'})
        failed = worker()
        _, original_method = rank.install_boundaries(failed, config, bad, 2, plan['uuids'])
        try:
            rejects(failed.main, 'wrong ready release token rejects before selected original snapshot')
            check(len(failed.energy.returned) == 6, 'failed release preserves warmup only and performs no selected snapshot')
        finally:
            failed.BoardEnergy.snapshot = original_method

        # Actual outer adapter delegation and restoration, using only the above
        # synthetic original main and inert Norm/composition/pointer entries.
        previous_load, previous_argv, previous_cdll = rank.load, sys.argv, rank.ctypes.CDLL
        env = {key: os.environ.get(key) for key in ('PM_SFT_CONTROL_DIR', 'WORLD_SIZE', 'LOCAL_RANK', 'CUDA_VISIBLE_DEVICES')}
        try:
            for fail in (False, True):
                output = directory / ('delegation-failure' if fail else 'delegation-success');output.mkdir()
                control = directory / ('sync-failure' if fail else 'sync-success');control.mkdir()
                miniature = {**plan, 'dispatch_admitted': True, 'sft_worker': str(worker_path),
                             'source_sha256': {str(worker_path): controller.sha(worker_path)},
                             'trainer_arguments': ['--model', 'e2b', '--repeats', '1']}
                small_plan = directory / ('failed-plan.json' if fail else 'completed-plan.json')
                small_plan.write_text(json.dumps(miniature))
                cfg = {**config, 'selected_plan': str(small_plan), 'selected_plan_sha256': controller.sha(small_plan),
                       'rank_adapter_sha256': controller.sha(RANK), 'output': str(output)}
                rank.write(control / 'config.json', cfg)
                rank.write(control / 'release.json', {'token': cfg['token'], 'status': 'ready'})
                current_worker = worker()
                pointer = SimpleNamespace(load=lambda *_: current_worker)
                def pointer_main():
                    actual = pointer.load(str(worker_path), '_synthetic_original_sft')
                    if fail:
                        raise RuntimeError('intentional selected delegate failure')
                    return actual.main()
                pointer.main = pointer_main
                composition = SimpleNamespace(load=lambda *_: pointer)
                composition.main = lambda: composition.load(plan['pointer_wrapper'], '_synthetic_pointer').main()
                norm = SimpleNamespace(load=lambda *_: composition)
                norm.main = lambda: norm.load(plan['composition_entry'], '_synthetic_composition').main()
                prior_methods = (norm.load, composition.load, pointer.load, Energy.snapshot)
                rank.load = lambda *_: norm
                rank.ctypes.CDLL = lambda *_: SimpleNamespace(prctl=lambda *_: 0)
                os.environ.update(PM_SFT_CONTROL_DIR=str(control), WORLD_SIZE='6', LOCAL_RANK='2',
                                  CUDA_VISIBLE_DEVICES=','.join(plan['uuids']))
                sys.argv = [str(RANK), '--run', '--worker-sha256', cfg['worker_sha256'], '--',
                            *miniature['trainer_arguments'], '--output', str(output)]
                try:
                    rank.main()
                except RuntimeError:
                    if not fail:
                        raise
                witness = json.loads((output / 'selected-PM-runtime-rank2.json').read_text())
                label = 'failure' if fail else 'success'
                check(witness['completed'] is (not fail) and witness['energy_boundary_delegations'] == 1,
                      label + ': actual outer adapter runtime completion/sole original import')
                check(witness['BoardEnergy_snapshot_restored'] and witness['norm_loader_restored']
                      and witness['all_nested_loaders_restored'] and witness['patched_nested_loader_count'] == 2
                      and (norm.load, composition.load, pointer.load, Energy.snapshot) == prior_methods,
                      label + ': original energy and all nested loader identities restored')
                check(not witness['Kineto_enabled'] and witness['original_SFT_source_forks'] == 0
                      and witness['original_SFT_arguments'] == [*miniature['trainer_arguments'], '--output', str(output)],
                      label + ': actual original argv/no fork/no Kineto witness')
                cfg['selected_plan_sha256'] = 'wrong'
                rejects(lambda: rank.admitted(cfg, [], cfg['worker_sha256']), label + ': changed root plan rejected before framework')
        finally:
            rank.load, sys.argv, rank.ctypes.CDLL = previous_load, previous_argv, previous_cdll
            for key, value in env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    signal.alarm(0)
    check('torch' not in sys.modules, 'final zero model/Torch/tensor-engine imports')
    elapsed, rss = time.monotonic() - began, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    check(elapsed < 110 and rss < 2 * 1024**3, 'CPU source-proof resource bound')
    result = {'schema': 'e2b_selected_PM_CPU_source_proof_v1', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'controller_sha256': controller.sha(CONTROLLER), 'rank_adapter_sha256': controller.sha(RANK),
        'plan_sha256': controller.sha(PLAN), 'proof_source_sha256': controller.sha(__file__),
        'controller_source_fork_sha256': plan['controller_source_fork_sha256'], 'actual_original_SFT_boundary_lines': anchors,
        'actual_original_SFT_phase_lines': {str(k): v for k, v in rank.phase_lines(sft_source).items()},
        'wall_seconds': elapsed, 'peak_RSS_bytes': rss, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
        'Torch_imports': 0, 'GPU_calls': 0, 'PM_binary_calls': 0, 'actual_tensor_payload_reads': 0,
        'actual_profile_or_counter_trace_reads': 0,
        'scope': 'Sealed controller exact source/AST inverse and original helper equivalence; default-off/held admission; actual SFT energy anchor AST; metadata-only synthetic main snapshot/rendezvous/order/return identity and selected loader success/failure/restoration. No model, collector availability, real device/source trajectory, PM rates, clock calibration or performance qualification.'}
    target = HERE / 'e2b-selected-PM-resume-20261008-CPU-proof-v1.json'
    with target.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False);stream.write('\n')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'sha256': controller.sha(target),
                      'wall_seconds': elapsed, 'RSS_bytes': rss}))


if __name__ == '__main__':
    main()
