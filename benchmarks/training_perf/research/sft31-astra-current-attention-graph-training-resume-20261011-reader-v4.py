"""Default-off compact N1 diagnostic reader; no admission, GPU or promotion."""
import argparse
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
PREFIX = 'sft31-astra-current-attention-graph-training-resume-20261011-'
LIMIT = 32 * 2**20


def require(value, message):
    if not value:
        raise ValueError(message)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def classify(stage, error):
    message = str(error).lower()
    if isinstance(error, FileNotFoundError):
        return 'incomplete_receipts'
    if any(word in message for word in ('memory', 'peak', 'residen', 'pool')):
        return 'memory_fit'
    if any(word in message for word in ('finite', 'adam', 'gradient')):
        return 'terminal_state'
    if any(word in message for word in ('barrier', 'status', 'cohort', 'attempt')):
        return 'capture_boundary'
    return stage


def assemble_verifier(plan, prep):
    worker = load(HERE / (PREFIX + 'worker-v4.py'), 'reader_graph_worker')
    controller = load(HERE / (PREFIX + 'controller-v4.py'), 'reader_graph_controller')
    ref = prep['arms']['candidate']['controller']
    path = Path(ref['path'])
    require(path.stat().st_size == ref['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest() == ref['sha256'],
            'Exact inherited controller source')
    base = load(path, 'reader_native_controller')
    # Pure construction only. Do not invoke the returned dispatcher/controller.
    # Its source emission uses the original earned plan; verifier gets exact AP.
    earned = dict(plan)
    earned.pop('numerical_capture')
    original = json.loads(Path(prep['arms']['candidate']['PREP']['path']).read_text())
    earned.update(default_off=False, dispatch_allowed=True, budget=original['budget'])
    dispatch, sources = controller.compose('candidate', plan, earned, base, worker)
    require("== 2 * c['raw_gathers'] + 2 * (n + 1) + 2" in sources['verifier'],
            'Reverse478 plus exactly two drains equals480')
    return dispatch.__globals__['verify_combined'], sources


def inspect(active, plan, prep):
    require(active.is_absolute() and active.is_dir() and not active.is_symlink(), 'Actual receipt directory')
    require(plan['numerical_capture']['contract']['attention_graph']['phases'] == ['forward', 'vjp'],
            'Reader scoped to exact two-key configuration')
    require(plan['job_label'] == prep['arms']['candidate']['job_label'], 'Exact final plan identity')
    verify, sources = assemble_verifier(plan, prep)
    verify(active, plan)
    ranks = []
    for rank in range(6):
        attention = json.loads((active / f'centered-attention-update1-backward-rank{rank}.json').read_text())
        graph = attention['manual_attention_scopes'][0]['attention_graph_boundary']
        ranks.append(dict(rank=rank, keys=graph['graph_keys'], replays=graph['graph_replays'],
            native_fallbacks=graph['native_fallbacks'], raw_barriers=graph['raw_barrier_calls'],
            extra_FSDP_drains=graph['extra_FSDP_drain_calls'], status_stages=len(graph['status_records']),
            extra_graph_resident_bytes=graph['extra_graph_resident_bytes'], peaks=graph['peak_records']))
    return dict(passed=True, ranks=ranks, native_count_verifier_sha256=hashlib.sha256(sources['verifier'].encode()).hexdigest(),
        raw_gathers_per_rank=237, protocol_device_joins_per_rank=480,
        terminal_parameters_per_rank=220, actual_productive_updates=1,
        scope='actual N1 route/count/capture/allocator-fit/terminal-finite only; separate root source/admission and whole-device monitoring gates required')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--active', type=Path)
    parser.add_argument('--plan', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(dict(default_off=True, GPU_calls=0)))
        return
    require(os.sched_getaffinity(0) == {44}, 'CPU44 only')
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('120s reader deadline')))
    signal.alarm(120)
    sys.dont_write_bytecode = True
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    sys.path[:0] = [str(HERE), str(HERE.parent)]
    reads = dict(source=0, metadata=0)
    def audit(event, arguments):
        if event == 'import':
            require(arguments[0].split('.')[0] not in ('torch', 'numpy', 'triton', 'safetensors', 'pynvml'), 'CPU metadata reader only')
        if event in ('subprocess.Popen', 'os.system', 'socket.connect'):
            raise ValueError('No process/network side effects')
        if event == 'open' and isinstance(arguments[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(arguments[0])); mode = arguments[1]
            require(not isinstance(mode, str) or not any(c in mode for c in 'wax+'), 'Read-only reader')
            if path.is_file():
                require(not path.is_symlink() and path.suffix not in ('.pt', '.pth', '.bin', '.safetensors')
                        and not path.name.endswith('.trace.json'), 'Compact regular inputs only')
                key = 'metadata' if path.suffix == '.json' else 'source'
                size = path.stat().st_size
                require(size <= 2 * 2**20 and reads[key] + size <= LIMIT, 'Bounded ' + key + ' intake')
                reads[key] += size
    sys.addaudithook(audit)
    began = time.monotonic(); stage = 'plan_and_source'
    result = dict(schema='graph_N1_reader_v4', independent_review=False, author_prepared=True,
        source_admission_gate_performed=False, whole_device_memory_gate_performed=False,
        performance_promoted=False, numerical_qualified=False, training_quality_qualified=False, GPU_calls=0)
    try:
        require(args.plan and args.plan.is_absolute() and args.active, 'Exact root final serialized AP and active directory required')
        raw = args.plan.read_bytes(); plan = json.loads(raw)
        result.update(plan_path=str(args.plan), plan_sha256=hashlib.sha256(raw).hexdigest(), active=str(args.active))
        require(plan['default_off'] is False and plan['dispatch_allowed'] is True, 'Final AP required; PREP is not runtime authority')
        prep = json.loads((HERE / (PREFIX + 'preparation-v4.json')).read_text())
        stage = 'native_route_counts_or_graph_receipts'
        result.update(inspect(args.active, plan, prep))
    except Exception as error:
        result.update(passed=False, failure_class=classify(stage, error), error_type=type(error).__name__, error=str(error))
    finally:
        signal.alarm(0)
    result.update(bytes_read=reads, seconds=time.monotonic()-began)
    print(json.dumps(result, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
