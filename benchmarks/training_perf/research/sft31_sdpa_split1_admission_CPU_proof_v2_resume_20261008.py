"""Prospective actual-shaped GPU/CPU admission checks using metadata stubs."""
import copy
import os
from pathlib import Path
import resource
import signal
import time

import sft31_sdpa_split1_probe_v2_resume_20261008 as w
import sft31_sdpa_split1_readout_v2_resume_20261008 as r


def main():
    began = time.monotonic()
    w.require(sorted(os.sched_getaffinity(0)) == [47], 'Owned CPU47')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU120s')))
    signal.alarm(120)
    real_sha, real_read = w.sha, w.read
    basic_path = w.HERE / 'sft31-sdpa-split1-resume-20261008-CPU-proof-v1.json'
    basic = real_read(basic_path)
    w.require(basic['status'] == 'SOURCE_INTERFACE_AND_TINY_NUMERICAL_CHECKS_PASS'
              and all(real_sha(p) == d for p, d in basic['source_sha256'].items()), 'Frozen22-check source proof')
    digest = 'a' * 64
    review = {'path': '/virtual/split1-root-review.json', 'sha256': digest}
    prep = {'default_off': True, 'dispatch_allowed': False, 'source_sha256': {},
            'fixture_sha256': {}, 'reference_sha256': {}, 'target': w.TARGET, 'budget': w.BUDGET, 'arms': w.ARMS}
    op = dict(prep, default_off=False, dispatch_allowed=True, root_source_admission=review,
              source_sha256={str(w.PREP): digest, review['path']: digest})
    binding = {'preparation': {'path': str(w.PREP), 'sha256': digest},
               'admitted_plan': {'path': str(w.ADMITTED), 'sha256': digest},
               'manifest': {'path': str(r.MANIFEST), 'sha256': digest}, 'job': str(r.JOB)}
    cpu_prep = {'default_off': True, 'dispatch_allowed': False, 'source_sha256': {},
                'operation': None, 'CPU_budget': r.CPU_BUDGET, 'policy': r.POLICY}
    cpu = dict(cpu_prep, default_off=False, dispatch_allowed=True, root_source_admission=review, operation=binding,
               source_sha256={str(r.CPU_PREP): digest, review['path']: digest,
                              str(w.ADMITTED): digest, str(r.MANIFEST): digest})
    command = [str(w.ROOT / 'benchmarks/.venv/bin/python'), str(w.HERE / 'sft31_sdpa_split1_probe_v2_resume_20261008.py'),
               '--run', '--plan', str(w.ADMITTED), '--output', '{output}']
    expanded = [x.replace('{output}', str(r.JOB / 'worker')) for x in command]
    closure = dict(op['source_sha256'], **{str(w.ADMITTED): digest})
    manifest = {'label': r.JOB.name, 'kind': 'diagnostic', 'diagnostic_timing': True,
                'gpus': [1], 'cpu_threads': 1, 'worker_threads': 1, 'max_ram_gib': 16,
                'timeout_seconds': 120, 'max_gpu_memory_mib': {'1': 4096},
                'environment': {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, 'command': command, 'source_sha256': closure}
    launch = {'job_sha256': digest, 'gpus': [1], 'cores': [23], 'command': expanded,
              'source_sha256': closure, 'environment': {'CUDA_VISIBLE_DEVICES': w.TARGET['UUID'], 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}}
    receipt = {'label': r.JOB.name, 'command': expanded, 'gpus': [1], 'reason': 'completed',
               'exit_code': 0, 'timed_out': False, 'wall_seconds': 20.}
    runtime = {'status': 'COMPLETED_SAME_INPUT_THREE_ARM_OPERATION', 'plan_sha256': digest, 'flags_restored': True,
               'training_calls': 0, 'optimizer_calls': 0, 'whole_model_cause_proved': False,
               'training_quality_qualified': False, 'full_TC_gradient_qualified': False, 'promotion': False,
               'resources': {'affinity': [23], 'Torch_threads': 1, 'Torch_interop_threads': 1,
                   'capability': w.TARGET['capability'], 'actual_UUID': w.TARGET['UUID'], 'wall_seconds': 18.,
                   'peak_RSS_bytes': 1024**3, 'allocated_bytes': 1024**3, 'reserved_bytes': 2 * 1024**3}}
    baseline = {str(w.PREP): prep, str(w.ADMITTED): op, str(r.CPU_PREP): cpu_prep, str(r.CPU_ADMITTED): cpu,
                str(r.MANIFEST): manifest, str(r.JOB / 'job.json'): manifest, str(r.JOB / 'launch.json'): launch,
                str(r.JOB / 'receipt.json'): receipt, str(r.JOB / 'worker/executed-plan.json'): op,
                str(r.JOB / 'worker/split1-probe.json'): runtime}
    current, checks = copy.deepcopy(baseline), []
    original_witness = r.witness_contract
    r.witness_contract = lambda *_: None
    w.sha = r.sha = lambda _: digest
    w.read = r.read = lambda path: copy.deepcopy(current[str(path)])
    try:
        w.admission(w.ADMITTED)
        r.admission(r.CPU_ADMITTED)
        checks.append('Positive actual-shaped GPU and CPU admissions')
        cases = [(str(r.MANIFEST), ('kind',), 'training'),
                 (str(r.JOB / 'job.json'), ('command',), ['wrong']),
                 (str(r.JOB / 'receipt.json'), ('exit_code',), 1),
                 (str(r.JOB / 'receipt.json'), ('timed_out',), True),
                 (str(r.JOB / 'receipt.json'), ('wall_seconds',), 121.),
                 (str(r.JOB / 'launch.json'), ('environment', 'CUDA_VISIBLE_DEVICES'), 'GPU6'),
                 (str(r.JOB / 'worker/split1-probe.json'), ('flags_restored',), False),
                 (str(r.JOB / 'worker/split1-probe.json'), ('training_calls',), 1),
                 (str(r.JOB / 'worker/split1-probe.json'), ('promotion',), True),
                 (str(r.JOB / 'worker/split1-probe.json'), ('resources', 'capability'), [8, 9]),
                 (str(r.JOB / 'worker/split1-probe.json'), ('resources', 'affinity'), [23, 24]),
                 (str(r.JOB / 'worker/split1-probe.json'), ('resources', 'reserved_bytes'), 4 * 2**30),
                 (str(r.CPU_ADMITTED), ('policy', 'row_rmse_multiplier'), .1),
                 (str(r.CPU_ADMITTED), ('operation', 'job'), '/different-job'),
                 (str(w.ADMITTED), ('arms',), ['different']),
                 (str(w.ADMITTED), ('source_sha256',), {})]
        for path, keys, replacement in cases:
            current = copy.deepcopy(baseline)
            target = current[path]
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = replacement
            try:
                r.admission(r.CPU_ADMITTED)
            except ValueError:
                checks.append('Reject ' + Path(path).name + ':' + '.'.join(keys))
            else:
                raise AssertionError('Changed admission accepted: ' + path + str(keys))
    finally:
        w.sha = r.sha = real_sha
        w.read = r.read = real_read
        r.witness_contract = original_witness
    import ast
    import hashlib
    import numpy as np
    import sft31_sdpa_split1_probe_resume_20261008 as original
    def selected(body, name):
        return ast.dump(next(x for x in ast.parse(body).body if isinstance(x, ast.FunctionDef) and x.name == name))
    w.require(selected(Path(w.__file__).read_text(), 'native_split1') == selected(Path(original.__file__).read_text(), 'native_split1'), 'Exact original22-check native route')
    checks.append('Local split1 native argument mapping remains source-AST exact')
    case = real_read(w.HERE / 'sft31-full-kv-reference-resume-20261008-rank3-preparation-v1.json')['case']
    operation = {'fixture': {'arrays': case['arrays'], 'metadata': case['metadata']}}
    metadata = real_read(case['metadata'])
    runtime = {'input_witnesses': {}, 'records': []}
    for name in ('Q', 'K', 'V', 'gO'):
        raw = r.array(case['arrays'], 'attention.' + name)
        layout = metadata['layouts']['attention.' + name]
        runtime['input_witnesses'][name] = {'shape': list(raw.shape), 'stride': layout['stride'], 'storage_offset': layout['storage_offset'],
            'sha256': hashlib.sha256(memoryview(raw)).hexdigest(), 'restored_exact': True}
    expected = r.witness_contract(operation, runtime)
    for repeat in range(3):
        for arm in w.ARMS:
            calls = []
            if repeat == 0:
                for same in expected:
                    call = {}
                    for name, val in same.items():
                        shape = val['shape']
                        call[name] = dict(val, stride=[shape[1]*shape[2]*shape[3], shape[2]*shape[3], shape[3], 1],
                            storage_offset=0, dtype='torch.float32', finite=True)
                    calls.append(call)
            runtime['records'].append({'arm': arm, 'repeat': repeat, 'consumed_F32_input_witnesses': calls})
    r.witness_contract(operation, runtime)
    checks.append('Actual retained fullBF16 and all12 nativeF32 argument witness bindings pass')
    changes = [('wrong original input hash', lambda d: d['input_witnesses']['Q'].__setitem__('sha256', 'f'*64)),
               ('wrong actual native incoming gradient', lambda d: d['records'][0]['consumed_F32_input_witnesses'][0]['gO'].__setitem__('sha256','f'*64)),
               ('wrong native query-head gang', lambda d: d['records'][0]['consumed_F32_input_witnesses'][0]['Q'].__setitem__('sha256',expected[1]['Q']['sha256'])),
               ('wrong native query tile', lambda d: d['records'][0]['consumed_F32_input_witnesses'][0]['Q'].__setitem__('shape',[1,4,1024,512])),
               ('wrong native input precision', lambda d: d['records'][0]['consumed_F32_input_witnesses'][0]['K'].__setitem__('dtype','torch.bfloat16')),
               ('missing native input call', lambda d: d['records'][0]['consumed_F32_input_witnesses'].pop()),
               ('nonfinite actual native V', lambda d: d['records'][0]['consumed_F32_input_witnesses'][0]['V'].__setitem__('finite',False))]
    for name, change in changes:
        bad = copy.deepcopy(runtime)
        change(bad)
        try:
            r.witness_contract(operation, bad)
        except ValueError:
            checks.append('Reject '+name)
        else:
            raise AssertionError('Changed actual input witness accepted:'+name)
    proof = {'schema': 'sft31_sdpa_split1_prospective_admission_CPU_proof_v3',
             'status': 'ACTUAL_SHAPED_ADMISSION_AND_SOURCE_INTERFACE_CHECKS_PASS', 'checks': checks,
             'reused_basic_proof': {'path': str(basic_path), 'sha256': real_sha(basic_path), 'checks': len(basic['checks'])},
             'source_sha256': {str(p): real_sha(p) for p in (Path(w.__file__), Path(r.__file__), Path(__file__), Path(original.__file__), basic_path)},
             'resources': {'affinity': [47], 'seconds': time.monotonic() - began,
                 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                 'GPU_calls': 0, 'framework_imports': 0},
             'limitations': 'Metadata stubs validate the prospective admission guards. Real executed receipts, original native GPU route, kernels, FP64 accuracy and timings still need actual jobs.'}
    path = w.HERE / 'sft31-sdpa-split1-resume-20261008-CPU-proof-v3.json'
    w.write(path, proof)
    print(__import__('json').dumps({'status': proof['status'], 'checks': len(checks), 'resources': proof['resources'], 'proof': str(path)}))


if __name__ == '__main__':
    main()
