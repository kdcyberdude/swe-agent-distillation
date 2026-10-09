"""CPU-only fake-CUDA clone ledger guards; no CUDA allocation or model load.

The independently retained real CPU autograd proof exercises actual nested
checkpoint callback/gradient order. This test exercises v2 budgeting and the
original v1 insufficient-cap failure with allocation-free BF16 tensor facades.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def load(name):
    path = HERE / name
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rejects(call):
    try:
        call()
    except RuntimeError:
        return
    raise AssertionError('Expected capture guard rejection')


def run():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-2:])
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '2'
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    observer = load('sft31_gpu_layout_gradient_observer_v2_resume_20261008.py')
    plan = json.loads((HERE / 'sft31-resume-20261008-gradient-capture-plan-v2.json').read_text())

    class FakeCudaBF16:
        def __init__(self, elements):
            self.shape = (elements,)
            self.dtype = torch.bfloat16
            self.device = SimpleNamespace(type='cuda')
        def numel(self): return self.shape[0]
        def element_size(self): return 2
        def stride(self): return (1,)
        def storage_offset(self): return 0
        def data_ptr(self): return 0
        def detach(self): return self
        def clone(self, memory_format=None): return FakeCudaBF16(self.numel())

    # Finish validation is exercised before the unchanged deferred serializer;
    # no actual GPU synchronization/serialization is needed for a ledger test.
    observer.original.Capture.finish = lambda self: None
    ranks = []
    for rank in range(6):
        capture = observer.Capture(rank, 'cpu', HERE, plan)
        ledger = capture.ledger
        for key, record in ledger['records'].items():
            capture.retain(key, FakeCudaBF16(record['bound_bytes'] // 2))
        clone_keys = set(capture.arrays)
        for module in ('A', 'B'):
            for call in range(4):
                for suffix in ('X', 'Y'):
                    key = f'checkpoint_recompute.layer9.q.lora_{module}.call{call}.{suffix}'
                    capture.retain(key, FakeCudaBF16(1024 * 8192))
        assert set(capture.arrays) == clone_keys and len(capture.omitted) == 16
        assert capture.bytes == ledger['full_bound_bytes']
        capture.finish()
        rejects(lambda: capture.retain('unadmitted.X', FakeCudaBF16(1)))
        fresh = observer.Capture(rank, 'cpu', HERE, plan)
        key = next(iter(ledger['records']))
        rejects(lambda: fresh.retain(key, FakeCudaBF16(ledger['records'][key]['bound_bytes'] // 2 + 1)))
        rejects(fresh.finish)
        small = json.loads(json.dumps(plan))
        small['capture']['GPU_clone_cap_bytes'][str(rank)] = ledger['full_bound_bytes'] * 6 // 5 - 1
        rejects(lambda: observer.Capture(rank, 'cpu', HERE, small))
        ranks.append({'rank': rank, 'bound_bytes': capture.bytes,
            'cap_bytes': plan['capture']['GPU_clone_cap_bytes'][str(rank)],
            'cap_headroom_fraction': plan['capture']['GPU_clone_cap_bytes'][str(rank)] / capture.bytes - 1,
            'clone_records': len(clone_keys), 'replay_metadata_only_records': len(capture.omitted)})

    original_plan = json.loads((HERE / 'sft31-resume-20261008-gradient-capture-plan.json').read_text())
    old = observer.original.Capture(1, 'cpu', HERE, original_plan)
    for key, record in plan['capture']['clone_accounting']['per_rank']['1']['records'].items():
        old.retain(key, FakeCudaBF16(record['bound_bytes'] // 2))
    # One replay of A inputs alone is enough to exhaust the v1 96-MiB cap.
    old.retain('checkpoint_recompute.layer9.q.lora_A.call0.X', FakeCudaBF16(1024 * 5376))
    rejects(lambda: old.retain('checkpoint_recompute.layer9.q.lora_A.call1.X', FakeCudaBF16(900 * 5376)))
    assert not torch.cuda.is_initialized()
    return {'schema': 'sft31_resume_20261008_clone_accounting_cpu_test_v2',
        'status': 'passed', 'per_rank': ranks, 'original_v1_clone_cap_failure_reproduced': True,
        'unknown_key_oversize_missing_required_and_under_20_percent_cap_guards': 'passed',
        'scope': 'Budget/retention policy tests with allocation-free CUDA BF16 facades; actual original CPU checkpoint and Mm/leaf schedule verified by the independent retained proof',
        'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)),
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'GPU_contexts': 0}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = run()
    if args.output:
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
    print(json.dumps(report))
