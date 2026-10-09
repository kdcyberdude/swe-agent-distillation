"""Prospective actual-shaped GPU/CPU admission checks using metadata stubs."""
import copy
import os
from pathlib import Path
import resource
import signal
import time

import sft31_sdpa_split1_probe_v3_resume_20261008 as w
import sft31_sdpa_split1_readout_v3_resume_20261008 as r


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
    command = [str(w.ROOT / 'benchmarks/.venv/bin/python'), str(w.HERE / 'sft31_sdpa_split1_probe_v3_resume_20261008.py'),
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
    runtime = {'status': 'COMPLETED_SAME_INPUT_THREE_ARM_OPERATION', 'plan_sha256': digest, 'flags_restored': True, 'native_scaled_backward_schema': w.SCALED_SCHEMA, 'records': [],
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
    import inspect
    import re
    from types import SimpleNamespace
    import sft31_sdpa_split1_probe_v2_resume_20261008 as previous_worker
    import sft31_sdpa_split1_readout_v2_resume_20261008 as previous_reader
    def function(module, name):
        return next(x for x in ast.parse(Path(module.__file__).read_text()).body
                    if isinstance(x, ast.FunctionDef) and x.name == name)
    old_route, route = function(previous_worker, 'native_split1'), function(w, 'native_split1')
    w.require(ast.dump(ast.Module(body=old_route.body[2:], type_ignores=[])) ==
              ast.dump(ast.Module(body=route.body[2:], type_ignores=[])),
              'All original native argument/math/return statements exact after signature binding')
    checks.append('Original native bridge arithmetic and math-value guards AST exact')
    for name in ('witness_contract', 'full_reference', 'errors', 'evaluate'):
        old_functions = {x.name: x for x in ast.parse(Path(previous_reader.__file__).read_text()).body if isinstance(x, ast.FunctionDef)}
        if name in old_functions:
            w.require(ast.dump(old_functions[name]) == ast.dump(function(r, name)), 'Unchanged reader arithmetic/witness: '+name)
            checks.append('Unchanged reader '+name)
    retained_path = w.HERE / 'sft31-sdpa-split1-resume-20261008-CPU-proof-v3.json'
    retained = real_read(retained_path)
    w.require(retained['status'] == 'ACTUAL_SHAPED_ADMISSION_AND_SOURCE_INTERFACE_CHECKS_PASS'
              and all(real_sha(p) == d for p,d in retained['source_sha256'].items()), 'Retained exact same-input witness proof')
    checks.append('Reuse successful retained 26-check witness/admission proof with exact pinned sources')
    header = w.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/include/ATen/ops/_scaled_dot_product_efficient_attention_backward_ops.h'
    schema = re.search(r'schema_str = "([^"]+)"', header.read_text()).group(1)
    w.require(w.SCALED_SCHEMA == 'aten::'+schema, 'Exact installed schema constant')
    parameters = inspect.signature(w.bind_scaled_backward).parameters
    names = ['grad_out_', 'query', 'key', 'value', 'attn_bias', 'out', 'logsumexp',
             'philox_seed', 'philox_offset', 'dropout_p', 'grad_input_mask', 'is_causal', 'scale']
    w.require(list(parameters) == names and all(parameters[n].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
              and parameters[n].default is inspect.Parameter.empty for n in names[:11])
              and parameters['is_causal'].default is False
              and parameters['scale'].kind == inspect.Parameter.KEYWORD_ONLY and parameters['scale'].default is None,
              'Pinned exact required/default/keyword-only schema binding')
    checks.append('Bind exact installed 11-required plus optional False and keyword-only scale schema')
    class Tensor:
        def __init__(self, name, shape=(1,4,1023,512)):
            self.name, self.shape = name, shape
        def transpose(self, a, b):
            shape = list(self.shape)
            shape[a], shape[b] = shape[b], shape[a]
            return Tensor(self.name+'.T'+str(a)+str(b), tuple(shape))
    args = [Tensor(n) for n in ('go','q','k','v','bias','out','lse','seed','offset')]
    args[2] = Tensor('k',(1,4,2047,512))
    args[3] = Tensor('v',(1,4,2047,512))
    args += [0.,[True,True,True,False],False]
    received = []
    def call(*positional, **keywords):
        received.append((positional,keywords))
        return tuple(Tensor(n) for n in ('qret','kret','vret','biasret'))
    fake = SimpleNamespace(ops=SimpleNamespace(aten=SimpleNamespace(_efficient_attention_backward=SimpleNamespace(default=call))))
    previous_worker.native_split1(fake,args,{'scale':1.})
    expected = received.pop()
    def encoded(sent):
        return ([v.name if isinstance(v,Tensor) else v for v in sent[0]],sent[1])
    accepted = [(args,{'scale':1.}), (args[:11],{'scale':1.}),
                (args[:11],{'is_causal':False,'scale':1.}),
                (args[:9],{'dropout_p':0.,'grad_input_mask':args[10],'scale':1.}),
                ([],dict(zip(names[:12],args),scale=1.))]
    for index,(positional,keywords) in enumerate(accepted):
        result = w.native_split1(fake,positional,keywords)
        w.require(encoded(received.pop()) == encoded(expected)
                  and [v.name for v in result] == ['qret.T12','kret.T12','vret.T12','biasret'], 'Same original native bridge for legal schema form')
        checks.append('Identical native operands/return for legal binding form '+str(index))
    bad = [(args[:10],{'scale':1.}), (args+[1.],{}),
           (args,{'scale':1.,'is_causal':False}), (args[:11],{'scale':1.,'unknown':1}),
           (args[:11],{}), (args[:11],{'scale':None}), (args[:11],{'scale':.5}),
           (args[:11],{'scale':1.,'is_causal':True}),
           (args[:9]+[.1,args[10]],{'scale':1.}),
           (args[:10]+[[True,True,True,True]],{'scale':1.})]
    for index,(positional,keywords) in enumerate(bad):
        try:
            w.native_split1(fake,positional,keywords)
        except (ValueError,TypeError):
            checks.append('Reject altered signature/math form '+str(index))
        else:
            raise AssertionError('Changed signature or derivative accepted')
    valid_metadata = {'records':[{'dispatch_signatures':[{'positional_count':11,'keyword_names':['scale']}] * 4}]}
    r.signature_contract(valid_metadata)
    checks.append('Independent reader accepts legal omitted-False metadata')
    for bad_signature in ({'positional_count':13,'keyword_names':[]},
                          {'positional_count':11,'keyword_names':[]},
                          {'positional_count':12,'keyword_names':['is_causal','scale']},
                          {'positional_count':11,'keyword_names':['scale','unknown']}):
        changed = copy.deepcopy(valid_metadata)
        changed['records'][0]['dispatch_signatures'][0] = bad_signature
        try:
            r.signature_contract(changed)
        except ValueError:
            checks.append('Reject invalid actual dispatch signature metadata '+str(bad_signature))
        else:
            raise AssertionError('Invalid dispatch metadata accepted')
    failed_job = w.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_sdpa_split1_resume_20261008_gpu1_v3'
    failure = real_read(failed_job/'receipt.json')
    failed_runtime = real_read(failed_job/'worker/split1-probe.json')
    w.require(failure['exit_code'] == 1 and failure['timed_out'] is False
              and failed_runtime['status']=='RUNNING' and failed_runtime['flags_restored'] is True
              and failed_runtime['records']==[] and all(not v for v in failed_runtime['timings'].values())
              and 'ValueError: Pinned native backward signature' in (failed_job/'log.txt').read_text(), 'Actual original closed1 failure retained')
    checks.append('Retain original CLOSED1 warmup failure with no fabricated actual call metadata')
    sources = [Path(w.__file__),Path(r.__file__),Path(__file__),Path(previous_worker.__file__),Path(previous_reader.__file__),
               retained_path,basic_path,header,failed_job/'receipt.json',failed_job/'log.txt',failed_job/'worker/split1-probe.json']
    proof = {'schema':'sft31_sdpa_split1_schema_canonicalization_CPU_proof_v4',
             'status':'PINNED_SCHEMA_BINDING_AND_UNCHANGED_ARITHMETIC_CHECKS_PASS', 'checks':checks,
             'reused_basic_proof':{'path':str(basic_path),'sha256':real_sha(basic_path),'checks':len(basic['checks'])},
             'reused_witness_proof':{'path':str(retained_path),'sha256':real_sha(retained_path),'checks':len(retained['checks'])},
             'source_sha256':{str(p):real_sha(p) for p in sources},
             'resources':{'affinity':[47],'seconds':time.monotonic()-began,
                 'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,'framework_imports':0},
             'limitations':'Failed actual archive lacks len(args)/kwargs metadata; omission of default False remains hypothesis. Legal pinned-schema bindings are source/stub proved; actual native execution, kernels, accuracy and timing require new admitted GPU job.'}
    path = w.HERE / 'sft31-sdpa-split1-resume-20261008-CPU-proof-v4.json'
    w.write(path,proof)
    print(__import__('json').dumps({'status':proof['status'],'checks':len(checks),'resources':proof['resources'],'proof':str(path)}))


if __name__ == '__main__':
    main()
