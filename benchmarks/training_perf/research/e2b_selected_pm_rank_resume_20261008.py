"""Default-off selected-path adapter at unchanged original SFT energy boundaries."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from e2b_pointer_profile_v2_resume_20261008 import load, sha
from pm_sft_pcie_rank_v1 import boundary_lines, phase_lines, write


def require(value, reason):
    if not value:
        raise ValueError(reason)


def install_boundaries(worker, config, control, rank, uuids):
    source = Path(worker.__file__).read_text()
    anchors, phases = boundary_lines(source), phase_lines(source)
    original = worker.BoardEnergy.snapshot
    state = {'active': False, 'completed': False, 'calls': 0, 'boundary_lines': anchors,
             'phase_lines': phases, 'original_main_filename': worker.main.__code__.co_filename,
             'original_main_first_line': worker.main.__code__.co_firstlineno}
    def snapshot(self):
        frame = sys._getframe(1)
        chosen = frame.f_code is worker.main.__code__ and frame.f_locals.get('repetition') == config['repetition']
        if chosen and frame.f_lineno == anchors['start']:
            require(not state['active'] and not state['completed']
                    and len(frame.f_locals['rows']) == config['repetition'], 'Unexpected selected warmup/update boundary')
            torch, dist = frame.f_locals['torch'], frame.f_locals['dist']
            write(control / f'rank{rank}.ready.json', {'token': config['token'], 'rank': rank, 'world': 6,
                'pid': os.getpid(), 'pgid': os.getpgrp(), 'uuid': uuids[rank], 'repetition': config['repetition'],
                'worker_sha256': config['worker_sha256'], 'selected_plan_sha256': config['selected_plan_sha256'],
                'monotonic_ns': time.monotonic_ns(), 'native_training_allocated_bytes': torch.cuda.memory_allocated(),
                'native_training_reserved_bytes': torch.cuda.memory_reserved(), 'boundary_lines': anchors})
            deadline = time.monotonic() + 60
            while not (control / 'release.json').exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError('Collector ready barrier exceeded60 seconds')
                time.sleep(.05)
            release = json.loads((control / 'release.json').read_text())
            require(release.get('token') == config['token'] and release.get('status') == 'ready',
                    'Controller aborted selected update')
            # Preserve the existing admitted PM adapter rendezvous exactly.
            dist.barrier()
            torch.cuda.synchronize()
            before = time.monotonic_ns()
            value = original(self)
            after = time.monotonic_ns()
            write(control / f'rank{rank}.start.json', {'token': config['token'], 'rank': rank,
                'monotonic_before_ns': before, 'monotonic_after_ns': after,
                'energy_monotonic_seconds': value['monotonic_seconds']})
            state['active'] = True
            state['calls'] += 1
            return value
        if chosen and frame.f_lineno == anchors['stop']:
            require(state['active'], 'Selected update never began')
            before = time.monotonic_ns()
            value = original(self)
            after = time.monotonic_ns()
            write(control / f'rank{rank}.stop.json', {'token': config['token'], 'rank': rank,
                'monotonic_before_ns': before, 'monotonic_after_ns': after,
                'energy_monotonic_seconds': value['monotonic_seconds'],
                'native_training_allocated_bytes': frame.f_locals['torch'].cuda.memory_allocated(),
                'native_training_reserved_bytes': frame.f_locals['torch'].cuda.memory_reserved()})
            state.update(active=False, completed=True)
            state['calls'] += 1
            return value
        if chosen and state['active'] and frame.f_lineno in phases:
            before = time.monotonic_ns()
            value = original(self)
            after = time.monotonic_ns()
            with (control / f'rank{rank}.phases.jsonl').open('a') as stream:
                stream.write(json.dumps({'token': config['token'], 'rank': rank, 'event': phases[frame.f_lineno],
                    'source_line': frame.f_lineno, 'monotonic_before_ns': before, 'monotonic_after_ns': after,
                    'energy_monotonic_seconds': value['monotonic_seconds'],
                    'scope': 'Original synchronized BoardEnergy snapshot bracket; no Kineto tracing or added phase synchronization'}) + '\n')
            state['calls'] += 1
            return value
        return original(self)
    worker.BoardEnergy.snapshot = snapshot
    return state, original


def admitted(config, arguments, worker_sha):
    plan_path = Path(config['selected_plan'])
    require(sha(plan_path) == config['selected_plan_sha256'], 'Controller selected plan changed')
    plan = json.loads(plan_path.read_text())
    require(plan['schema'] == 'e2b_selected_PM_plan_v1' and plan['dispatch_admitted'] is True,
            'Selected PM rank requires root admission')
    require(config['repetition'] == 1 and plan['PM']['selected_repetition'] == 1 and plan['norm_arm'] == 'fused'
            and plan['norm_candidate_ranks'] == list(range(6)), 'Selected PM arithmetic/update contract differs')
    expected = [*plan['trainer_arguments'], '--output', config['output']]
    require(arguments == expected, 'Controller actual original SFT arguments differ')
    require(worker_sha == config['worker_sha256'] == plan['source_sha256'][plan['sft_worker']],
            'Original SFT hash differs')
    require(sha(__file__) == config['rank_adapter_sha256'], 'Selected rank adapter changed')
    require(os.environ.get('WORLD_SIZE') == '6' and os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['uuids'],
            'Exact ordered six-GPU scope required')
    for path, expected_hash in plan['source_sha256'].items():
        require(sha(path) == expected_hash, 'Pinned selected PM source changed: ' + path)
    return plan, plan_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--worker-sha256')
    parser.add_argument('worker_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'Torch_imports': 0, 'GPU_calls': 0, 'PM_calls': 0}))
        return
    arguments = args.worker_args[1:] if args.worker_args[:1] == ['--'] else args.worker_args
    control = Path(os.environ['PM_SFT_CONTROL_DIR'])
    config = json.loads((control / 'config.json').read_text())
    plan, plan_path = admitted(config, arguments, args.worker_sha256)
    rank, uuids = int(os.environ['LOCAL_RANK']), plan['uuids']
    require(0 <= rank < 6, 'Unknown selected rank')
    parent = os.getppid()
    require(parent > 1 and ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) == 0
            and os.getppid() == parent, 'Rank parent-death guard failed')
    fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    write(control / f'rank{rank}.boot.json', {'token': config['token'], 'rank': rank, 'pid': os.getpid(),
        'pgid': os.getpgrp(), 'proc_start_ticks': int(fields[19]), 'selected_plan_sha256': sha(plan_path)})
    norm = load(plan['norm_entry'], '_e2b_selected_PM_norm')
    prior_norm_load, patched, boundary = norm.load, [], []
    def pointer_dispatch(module):
        prior = module.load
        patched.append((module, prior))
        def pointer_load(path, name):
            worker = prior(path, name)
            if str(path) == plan['sft_worker']:
                require(not boundary and worker.__file__ == plan['sft_worker']
                        and worker.main.__code__.co_filename == plan['sft_worker'], 'Original SFT code/sole load differs')
                state, original = install_boundaries(worker, config, control, rank, uuids)
                boundary.append((worker, state, original))
            return worker
        module.load = pointer_load
        return module
    def norm_load(path, name):
        module = prior_norm_load(path, name)
        if str(path) == plan['composition_entry']:
            prior = module.load
            patched.append((module, prior))
            def composition_load(path, name):
                loaded = prior(path, name)
                return pointer_dispatch(loaded) if str(path) == plan['pointer_wrapper'] else loaded
            module.load = composition_load
        return module
    norm.load = norm_load
    sys.argv = [plan['norm_entry'], '--plan', str(plan_path), '--output', config['output'], '--norm-arm', 'fused', '--run']
    completed = False
    try:
        norm.main()
        require(len(boundary) == 1 and boundary[0][1]['completed'], 'Selected energy boundary not completed exactly once')
        completed = True
        if rank == 0:
            result_path = Path(config['output']) / 'result.json'
            result = json.loads(result_path.read_text())
            result.update(diagnostic_timing=True, pm_capture='pm/receipt.json',
                          pm_capture_scope='Selected GPU2 device-wide strict-contained PM intervals; all timing excluded from performance curves')
            result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    finally:
        for worker, state, original in boundary:
            worker.BoardEnergy.snapshot = original
        norm.load = prior_norm_load
        for module, prior in reversed(patched):
            module.load = prior
        witness = {'schema': 'e2b_selected_PM_rank_runtime_v1', 'rank': rank, 'completed': completed,
            'plan_sha256': sha(plan_path), 'entry_sha256': sha(__file__), 'original_SFT_source_sha256': args.worker_sha256,
            'original_SFT_source_forks': 0, 'selected_norm_arm': 'fused', 'selected_compact_pointer': True,
            'energy_boundary_delegations': len(boundary), 'boundary': boundary[0][1] if boundary else None,
            'BoardEnergy_snapshot_restored': all(worker.BoardEnergy.snapshot is original for worker, _, original in boundary),
            'norm_loader_restored': norm.load is prior_norm_load,
            'patched_nested_loader_count': len(patched),
            'all_nested_loaders_restored': all(module.load is prior for module, prior in patched),
            'original_SFT_arguments': arguments, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
            'Kineto_enabled': False, 'tensor_clones': 0, 'tensor_captures': 0,
            'performance_evidence': False, 'quality_evidence': False, 'automatic_promotion': False}
        with (Path(config['output']) / f'selected-PM-runtime-rank{rank}.json').open('x') as stream:
            json.dump(witness, stream, indent=2, allow_nan=False)
            stream.write('\n')


if __name__ == '__main__':
    main()
