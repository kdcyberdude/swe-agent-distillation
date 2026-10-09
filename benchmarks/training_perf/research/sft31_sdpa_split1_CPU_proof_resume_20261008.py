"""Bounded CPU source/interface proof; no native GPU or model execution."""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import signal
import tempfile
import time
from types import SimpleNamespace

import sft31_sdpa_split1_probe_resume_20261008 as worker
import sft31_sdpa_split1_readout_resume_20261008 as reader


def main():
    start = time.monotonic()
    worker.require(sorted(os.sched_getaffinity(0)) == [47], 'Owned source CPU47')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU source120s')))
    signal.alarm(120)
    checks = []

    def check(value, label):
        worker.require(value, label)
        checks.append(label)

    class Tensor:
        def __init__(self, name, shape=(1, 4, 1023, 512)):
            self.name, self.shape = name, shape

        def transpose(self, a, b):
            dims = list(self.shape)
            dims[a], dims[b] = dims[b], dims[a]
            return Tensor(f'{self.name}.T{a}{b}', tuple(dims))

    received = []

    def call(*args, **kwargs):
        received.append((args, kwargs))
        return tuple(Tensor(name) for name in ('qret', 'kret', 'vret', 'biasret'))

    fake = SimpleNamespace(ops=SimpleNamespace(aten=SimpleNamespace(
        _efficient_attention_backward=SimpleNamespace(default=call))))
    args = [Tensor(name) for name in ('go', 'q', 'k', 'v', 'bias', 'out', 'lse', 'seed', 'offset')]
    args[2] = Tensor('k', (1, 4, 2047, 512))
    args[3] = Tensor('v', (1, 4, 2047, 512))
    args.extend([0., [True, True, True, False], False])
    result = worker.native_split1(fake, args, {'scale': 1.})
    sent, kwargs = received[0]
    check(len(sent) == 16 and kwargs == {'scale': 1., 'num_splits_key': 1}, 'Exact native16-argument route with only local key split')
    check([x.name for x in sent[:4]] == ['go.T12', 'q.T12', 'k.T12', 'v.T12'], 'Exact C++ consumed operand transpositions')
    check(sent[4] is args[4] and sent[5].name == 'out.T12' and sent[6:10] == (None, None, 1023, 2047), 'Same bias/output/dense lengths')
    check(sent[10:16] == (args[6], 0., args[7], args[8], 0, False), 'Same saved LSE/dropout/RNG/explicit-mask/bias derivative')
    check([x.name for x in result] == ['qret.T12', 'kret.T12', 'vret.T12', 'biasret'], 'Exact returned C++ gradient transpositions')
    for index, replacement in ((9, .1), (10, [True, True, True, True]), (11, True)):
        changed = list(args)
        changed[index] = replacement
        try:
            worker.native_split1(fake, changed, {'scale': 1.})
        except ValueError:
            check(True, 'Reject changed native math argument' + str(index))
        else:
            raise AssertionError('Changed native derivative accepted')
    for kwargs in ({}, {'scale': .5}, {'scale': 1., 'unsupported': 1}):
        try:
            worker.native_split1(fake, args, kwargs)
        except ValueError:
            check(True, 'Reject scale/signature' + str(kwargs))
        else:
            raise AssertionError('Changed scale/signature accepted')
    native = (worker.HERE / 'sft31-attention-tail-primary-sources-v1/attention_backward.cu').read_text()
    check('std::nullopt);  // num_split_keys' in native and 'grad_input_mask[3],' in native
          and 'grad_q.transpose(1, 2), grad_k.transpose(1, 2), grad_v.transpose(1, 2)' in native,
          'Mapping is bound to pinned original C++ scaled/native bridge')
    check('p.num_splits_key = 1;' in native and 'num_splits_key.value_or(1) <= 1' in native,
          'Pinned global determinism forces one split and forbids multiple')
    for path in (Path(worker.__file__), Path(reader.__file__)):
        ast.parse(path.read_text())
        check(True, 'Compile source AST ' + path.name)
    check(worker.BUDGET['worker_seconds'] < worker.BUDGET['queue_seconds'] == 120
          and worker.TARGET['physical_GPU'] == 1 and reader.CPU_BUDGET['threads'] == 1,
          'Pinned non-GPU6 resources and deadlines')
    check(reader.POLICY == {'bf16_ulp_multiplier': 1.5, 'global_rms_allowance': 1e-6, 'row_rmse_multiplier': .0045},
          'Original represented-output accuracy policy preserved')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    from sft31_sdpa_fp64_reference_v1 import metrics
    raw = np.array([0x3f80, 0xbf80, 0], dtype='<u2')
    check(reader.values(raw).tolist() == [1., -1., 0.], 'Exact represented BF16 decoding')
    reference = np.zeros((1, 2, 512))
    reference[:, 1] = 1.
    actual = reference.copy()
    actual[0, 0, 0] = 1e-10
    verdict, _, _ = metrics(reference, actual, [0, 1], [0], reader.POLICY)
    check(verdict['row_budget_pass'] is False and verdict['row_violations'] == 1,
          'Nonzero error on exactly zero reference row stays failure')
    report = reader.errors(actual, reference)
    check(report['zero_reference_rows'] == report['nonzero_error_on_zero_reference_rows'] == 1,
          'Raw error diagnostic discloses exact-zero cancellation rows')
    with tempfile.TemporaryDirectory(prefix='sft31-split1-source-') as directory:
        p = Path(directory) / 'tiny.safetensors'
        header = json.dumps({'x': {'dtype': 'BF16', 'shape': [3], 'data_offsets': [0, 6]}}).encode()
        p.write_bytes(len(header).to_bytes(8, 'little') + header + raw.tobytes())
        check(np.array_equal(reader.array(p, 'x'), raw), 'Independent actual safetensors payload offset')
    check('torch' not in __import__('sys').modules, 'No Torch/framework/GPU import')
    proof = {'schema': 'sft31_sdpa_split1_source_interface_CPU_proof_v1',
             'status': 'SOURCE_INTERFACE_AND_TINY_NUMERICAL_CHECKS_PASS', 'checks': checks,
             'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'seconds': time.monotonic() - start,
                 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                 'GPU_calls': 0, 'model_calls': 0, 'native_GPU_arithmetic_calls': 0},
             'source_sha256': {str(p): worker.sha(p) for p in (Path(worker.__file__), Path(reader.__file__), Path(__file__))},
             'limitations': 'Does not execute native GPU bridge, full same-input reference, performance or root/actual receipt admission. Root admission and real native route/kernel evidence remain required.'}
    path = worker.HERE / 'sft31-sdpa-split1-resume-20261008-CPU-proof-v1.json'
    worker.write(path, proof)
    print(json.dumps({'status': proof['status'], 'checks': len(checks), 'resources': proof['resources'], 'proof': str(path)}))


if __name__ == '__main__':
    main()
