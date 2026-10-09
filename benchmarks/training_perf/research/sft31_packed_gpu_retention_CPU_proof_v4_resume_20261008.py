"""Bounded append-only launcher, metadata admission and frozen-body proof."""
import ast
import contextlib
import copy
import inspect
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
import types

import sft31_packed_gpu_retention_sft_v2_resume_20261008 as worker
import sft31_packed_gpu_retention_readout_v2_resume_20261008 as reader
from sft31_packed_gpu_retention_sft_resume_20261008 import HERE, ROOT, require, read, sha, write


def code_contract(code):
    return (code.co_code, tuple(code_contract(x) if isinstance(x, types.CodeType) else x for x in code.co_consts),
            code.co_names, code.co_varnames, code.co_argcount, code.co_kwonlyargcount, code.co_flags)


def main():
    began = time.monotonic()
    require(sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU45/no visible CUDA')
    require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')), 'One math thread')
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU120s')))
    signal.alarm(120)
    checks = []
    def check(value, name):
        require(value, name); checks.append(name)
    old_worker_codes = {k:code_contract(v.__code__) for k,v in vars(worker.prior).items()
                        if isinstance(v, types.FunctionType) and v.__module__ == worker.prior.__name__}
    old_reader_codes = {k:code_contract(v.__code__) for k,v in vars(reader.prior).items()
                        if isinstance(v, types.FunctionType) and v.__module__ == reader.prior.__name__}
    old_bindings = {arm:reader.ORIGINAL_BINDING(arm) for arm in ('operation','control','retain')}
    entry, output = worker.prepared(), reader.prepared()
    check(all(code_contract(getattr(entry,k).__code__) == value for k,value in old_worker_codes.items()),
          'All165 frozen worker lines and every function code contract unchanged')
    for k,value in old_reader_codes.items():
        if k not in ('main','expected_binding'):
            check(code_contract(getattr(output,k).__code__) == value, 'Frozen reader function code unchanged: '+k)
    for function,routes in ((reader.ORIGINAL_BINDING,reader.BINDING_ROUTES),(reader.ORIGINAL_MAIN,reader.MAIN_ROUTES)):
        original = inspect.getsource(function); changed = original
        for before,after,count in routes:
            check(changed.count(before) == count and after not in changed, 'Exact route count: '+before)
            changed = changed.replace(before,after)
        restored = changed
        for before,after,count in reversed(routes):
            restored = restored.replace(after,before)
        check(restored == original and ast.dump(ast.parse(restored)) == ast.dump(ast.parse(original)),
              'Inverse AST/body equivalence: '+function.__name__)
    check(output.expected_binding('operation') == old_bindings['operation'], 'Original qualified operation binding unchanged')
    for arm in ('control','retain'):
        binding = output.expected_binding(arm)
        check(binding['preparation'] == str(entry.PREP) and binding['admitted_plan'] == str(entry.ADMITTED)
              and binding['manifest'].endswith(arm+'-manifest-v3.json') and binding['job'].endswith(arm+'_resume_20261008_v3'),
              'Exact fresh full-update metadata routes: '+arm)
    prep = read(entry.PREP)
    old_prep = read(HERE/'sft31-packed-gpu-retention-resume-20261008-preparation-v1.json')
    check(prep['default_off'] is True and prep['dispatch_allowed'] is False, 'Fresh GPU preparation remains default off')
    check(all(prep[k] == v for k,v in old_prep.items() if k not in ('schema','queue_templates','source_sha256')), 'All original objective/budget/accuracy policies exact')
    check(all(prep['source_sha256'].get(p) == digest for p,digest in old_prep['source_sha256'].items()), 'Every original source pin retained')
    check(all(sha(p) == digest for p,digest in prep['source_sha256'].items()), 'Every fresh source pin current')
    original_templates = old_prep['queue_templates']
    templates = prep['queue_templates']
    parser_jobs = []
    for arm in ('control','retain'):
        old = original_templates['sft31_packed_gpu_retention_'+arm+'_resume_20261008_v2']
        new = templates['sft31_packed_gpu_retention_'+arm+'_resume_20261008_v3']
        check({k:v for k,v in new.items() if k not in ('label','command')} == {k:v for k,v in old.items() if k not in ('label','command')},
              'Exact original queue diagnostic/resource/environment contract: '+arm)
        expected = [x.replace('sft31_packed_gpu_retention_sft_resume_20261008.py','sft31_packed_gpu_retention_sft_v2_resume_20261008.py')
                    .replace('admitted-plan-v2.json','admitted-plan-v3.json') for x in old['command']]
        expected.insert(3,'--')
        check(new['command'] == expected and new['command'][3] == '--', 'Sole launcher separator and declared worker/plan routes: '+arm)
        mf_prep = read(HERE/('sft31-packed-gpu-retention-resume-20261008-'+arm+'-manifest-preparation-v2.json'))
        check(mf_prep['prospective_manifest'] == new and mf_prep['default_off'] is True and mf_prep['dispatch_allowed'] is False,
              'Held manifest equals exact prepared queue template: '+arm)
        parser_jobs.append({'old':old['command'][1:],'new':new['command'][1:]})
    cpu_path = HERE/'sft31-packed-gpu-retention-sft-readout-resume-20261008-preparation-v2.json'
    cpu = read(cpu_path); old_cpu = read(HERE/'sft31-packed-gpu-retention-sft-readout-resume-20261008-preparation-v1.json')
    check(all(cpu[k] == v for k,v in old_cpu.items() if k not in ('schema','source_sha256','command','expected_result')), 'Original CPU admission and 110/120 resource policies exact')
    check(cpu['expected_result'].endswith('result-v2.json') and cpu['command'][cpu['command'].index('timeout')+1] == '110s',
          'Fresh CPU output route and root required external110s cap')
    check(all(sha(p) == digest for p,digest in cpu['source_sha256'].items()), 'Every CPU prospective source pin exact')
    for module in (entry, output):
        previous = sys.argv
        try:
            sys.argv = ['default-off']
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream): module.main()
            check(json.loads(stream.getvalue()) == {'status':'DEFAULT_OFF','GPU_calls':0}, 'Actual facade default-off parser: '+module.__name__)
        finally: sys.argv = previous
    check('torch' not in sys.modules, 'Worker/readout metadata proof imported no framework')
    with tempfile.TemporaryDirectory(prefix='sft31-retention-launcher-') as temp:
        base=Path(temp); review=base/'review.json'; review.write_text('{}\n')
        admitted=base/'plan.json'
        plan={**copy.deepcopy(prep),'default_off':False,'dispatch_allowed':True,
              'root_source_admission':{'path':str(review),'sha256':sha(review)},
              'source_sha256':{**prep['source_sha256'],str(entry.PREP):sha(entry.PREP),str(review):sha(review)}}
        original_admitted=entry.ADMITTED; entry.ADMITTED=admitted
        try:
            write(admitted,plan)
            check(entry.admission(admitted) == plan, 'Actual frozen admission accepts fresh prep2 exact root closure')
            for name,mutate in [('resource',lambda p:p['budget'].update(worker_seconds=331)),
                                ('source',lambda p:p['source_sha256'].update({worker.SOURCE.as_posix():'0'*64})),
                                ('arithmetic',lambda p:p.update(arithmetic_change=True)),
                                ('route',lambda p:p['queue_templates'][next(iter(p['queue_templates']))]['command'].remove('--'))]:
                bad=copy.deepcopy(plan); mutate(bad); admitted.write_text(json.dumps(bad))
                try: entry.admission(admitted)
                except ValueError: check(True,'Fresh actual admission rejects: '+name)
                else: raise AssertionError('Accepted '+name)
        finally: entry.ADMITTED=original_admitted
        for arm,template in [(arm,templates['sft31_packed_gpu_retention_'+arm+'_resume_20261008_v3']) for arm in ('control','retain')]:
            # No queue, lease, model, output or CUDA behavior is invented. Only
            # archival metadata admission is exercised on temporary raw files.
            job=base/template['label']; job.mkdir(); (job/'sources').mkdir()
            local_prep=copy.deepcopy(prep); local_prep['source_sha256']={}; local_prep['fixture_sha256']={}
            prep_path=base/(arm+'-prep.json'); write(prep_path,local_prep)
            plan_path=base/(arm+'-plan.json')
            local_plan={**local_prep,'default_off':False,'dispatch_allowed':True,
                        'root_source_admission':{'path':str(review),'sha256':sha(review)},
                        'source_sha256':{str(prep_path):sha(prep_path),str(review):sha(review)}}
            write(plan_path,local_plan)
            closure={**local_plan['source_sha256'],str(plan_path):sha(plan_path)}
            manifest={**template,'source_sha256':closure}; mf_path=base/(arm+'-manifest.json');write(mf_path,manifest)
            write(job/'job.json',manifest)
            for name,digest in closure.items(): (job/'sources'/digest).write_bytes(Path(name).read_bytes())
            command=[x.replace('{output}',str(job/'worker')) for x in template['command']]
            launch={'job_sha256':sha(job/'job.json'),'source_sha256':closure,'command':command,'gpus':template['gpus']}
            receipt={'command':command,'label':template['label'],'gpus':template['gpus'],'exit_code':0,'reason':'completed',
                     'timed_out':False,'resource_violation':None,'wall_seconds':1.}
            write(job/'launch.json',launch);write(job/'receipt.json',receipt)
            binding={'preparation':str(prep_path),'admitted_plan':str(plan_path),'manifest':str(mf_path),'job':str(job)}
            check(output.actual_job(binding)[0] == local_plan, 'Actual unchanged reader accepts fresh launcher archive: '+arm)
            bad=copy.deepcopy(manifest);bad['command'].remove('--');mf_path.write_text(json.dumps(bad))
            try: output.actual_job(binding)
            except ValueError: check(True,'Reader rejects missing separator in prospective archive: '+arm)
            else: raise AssertionError('Accepted missing separator')
    # Execute the exact installed parser body and original stdlib actions.
    # A whole Torch import cannot map libtorch_cpu.so under this AS2GiB cap;
    # no framework or CUDA dispatch is required to exercise argparse semantics.
    from argparse import ArgumentParser, REMAINDER
    from enum import Enum
    installed = ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch'
    run_source = installed/'distributed/run.py'
    actions_source = installed/'distributed/argparse_util.py'
    enum_source = installed/'numa/binding.py'
    parser_scope = {'ArgumentParser':ArgumentParser,'REMAINDER':REMAINDER,'Enum':Enum,'__name__':'installed_parser_metadata_only'}
    exec(compile(actions_source.read_text(),str(actions_source),'exec'),parser_scope)
    enum_node = next(n for n in ast.parse(enum_source.read_text()).body if isinstance(n,ast.ClassDef) and n.name == 'AffinityMode')
    exec(compile(ast.Module(body=[enum_node],type_ignores=[]),str(enum_source),'exec'),parser_scope)
    parser_scope['_AffinityMode'] = parser_scope['AffinityMode']
    parser_node = next(n for n in ast.parse(run_source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name == 'get_args_parser')
    exec(compile(ast.Module(body=[parser_node],type_ignores=[]),str(run_source),'exec'),parser_scope)
    parser_rows = []
    for parser_job in parser_jobs:
        rejected = False
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            try: parser_scope['get_args_parser']().parse_args(parser_job['old'])
            except SystemExit as exc: rejected = exc.code == 2
        args = parser_scope['get_args_parser']().parse_args(parser_job['new'])
        parser_rows.append({'old_ambiguous_run_rejected':rejected,
                           'old_error':error.getvalue().splitlines()[-1],
                           'nproc_per_node':args.nproc_per_node,'standalone':args.standalone,'run_path':args.run_path,
                           'training_script':args.training_script,'training_script_args':args.training_script_args})
    parser_report = {'rows':parser_rows,'exact_installed_parser_AST':True,'original_env_actions_and_affinity_enum':True,
                     'framework_imports':0,'CUDA_calls':0,'CUDA_visible':os.environ['CUDA_VISIBLE_DEVICES'],
                     'limit':'Installed get_args_parser source body executed without importing the entire Torch module; whole-module import was infeasible under AS2GiB.'}
    check('torch' not in sys.modules and parser_report['CUDA_visible'] == '', 'Installed parser metadata execution imports no framework or CUDA')
    for arm,row in zip(('control','retain'),parser_report['rows']):
        check(row['old_ambiguous_run_rejected'] is True and row['nproc_per_node'] == '6' and row['standalone'] is True
              and row['run_path'] is False and row['training_script'] == str(Path(worker.__file__).resolve())
              and row['training_script_args'] == ['--run','--plan',str(entry.ADMITTED),'--mode',arm,'--output','{output}'],
              'Installed torchrun now passes every exact worker argument to all6 ranks: '+arm)
    proof_paths=[Path(__file__),Path(worker.__file__),Path(reader.__file__),worker.SOURCE,reader.SOURCE,entry.PREP,cpu_path,
                 *[HERE/('sft31-packed-gpu-retention-resume-20261008-'+arm+'-manifest-preparation-v2.json') for arm in ('control','retain')],run_source,actions_source,enum_source]
    result={'status':'FROZEN_LARGE_SFT_LAUNCHER_ROUTES_AND_ARCHIVE_ADMISSION_CPU_PROVED','checks':checks,
            'source_sha256':{str(p):sha(p) for p in proof_paths},'installed_torchrun_parser':parser_report,
            'resources':{'CPU':45,'threads':1,'RAM_cap_GiB':2,'seconds':time.monotonic()-began,
                         'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         'framework_imports_main':0,'framework_imports_installed_parser_AST':0,'GPU_calls':0},
            'scope':'Launcher/version metadata only. All original selected worker/state/numerical/cache bodies retained. No actual GPU or training result; no policy or quality waiver.'}
    path=HERE/'sft31-packed-gpu-retention-resume-20261008-CPU-proof-v4.json';write(path,result)
    print(json.dumps({'status':result['status'],'checks':len(checks),'proof':str(path),'sha256':sha(path),'resources':result['resources']}))


if __name__=='__main__':
    main()
