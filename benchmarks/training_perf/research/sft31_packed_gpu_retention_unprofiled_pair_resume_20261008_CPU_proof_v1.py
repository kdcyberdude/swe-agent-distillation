"""CPU metadata checks for the explicit600/630 whole-job diagnostic ceiling."""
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
import sys
import tempfile
import time

import sft31_packed_gpu_retention_unprofiled_pair_resume_20261008_worker_v1 as worker
import sft31_packed_gpu_retention_unprofiled_pair_resume_20261008_readout_v1 as reader

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-packed-gpu-retention-unprofiled-pair-resume-20261008-'


def main():
    began = time.monotonic()
    require, read, sha, write = worker.prior.require, worker.prior.read, worker.prior.sha, worker.prior.write
    require(sorted(os.sched_getaffinity(0)) == [47] and os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU47/no CUDA')
    require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'One math thread')
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU110s')))
    signal.alarm(110)
    checks = []
    def check(value, name):
        require(value, name)
        checks.append(name)
    def reject(name, call):
        try:
            call()
        except (ValueError, KeyError):
            checks.append(name)
        else:
            raise AssertionError('Accepted ' + name)
    entry, output = worker.prepared(), reader.prepared()
    for name, function, routes in (
            ('worker', worker.ORIGINAL_MAIN, worker.MAIN_ROUTES),
            ('queued ownership', worker.ORIGINAL_QUEUED, worker.QUEUED_ROUTES),
            ('reader binding', reader.ORIGINAL_BINDING, reader.BINDING_ROUTES),
            ('reader main', reader.ORIGINAL_MAIN, reader.MAIN_ROUTES),
            ('archive performance metadata', reader.RAW_ACTUAL_JOB, reader.ACTUAL_JOB_ROUTES),
            ('full state pair queue cap', reader.RAW_PAIR, reader.PAIR_ROUTES)):
        original = inspect.getsource(function)
        changed = original
        for before, after, count in routes:
            require(changed.count(before) == count and after not in changed, 'Exact route: ' + name)
            changed = changed.replace(before, after)
        inverse = changed
        for before, after, count in reversed(routes):
            inverse = inverse.replace(after, before)
        check(inverse == original and ast.dump(ast.parse(inverse)) == ast.dump(ast.parse(original)),
              'Exact inverse original body: ' + name)
    old = read(HERE/'sft31-packed-gpu-retention-timeout-audit-resume-20261008-preparation-v1.json')
    prep = read(entry.PREP)
    allowed = {'schema', 'budget', 'queue_templates', 'source_sha256', 'whole_job_cost_decision', 'worker_arguments', 'qualification_gates', 'unprofiled_performance_decision'}
    check({k:v for k,v in prep.items() if k not in allowed} == {k:v for k,v in old.items() if k not in allowed},
          'All original selected objective/fixtures/qualification/ownership fields unchanged')
    check({k:v for k,v in prep['budget'].items() if k not in ('worker_seconds','queue_seconds')} ==
          {k:v for k,v in old['budget'].items() if k not in ('worker_seconds','queue_seconds')}
          and prep['budget']['worker_seconds'] == 600 and prep['budget']['queue_seconds'] == 630,
          'Only explicit whole-job600/630 limits change; every GPU/CPU/RAM cap preserved')
    check(all(prep['source_sha256'].get(p) == digest for p,digest in old['source_sha256'].items()),
          'All151 previous source pins preserved')
    check(all(sha(p) == digest for p,digest in prep['source_sha256'].items()), 'Every prospective source pin current')
    audit_path = HERE/'sft31-packed-gpu-retention-timeout-audit-resume-20261008-result-v1.json'
    audit = read(audit_path)
    check(audit['historical_source_pins_identical'] == 63 and audit['current_control_completed_measured_updates'] == 0
          and all(sha(p) == digest for p,digest in audit['source_sha256'].items()), 'Actual failure and historical timing/source receipts independently pinned')
    check(prep['whole_job_cost_decision'] == {'path':str(audit_path),'sha256':sha(audit_path),
          'decision':audit['cost_decision']}, 'Exact retained evidence and finite1260-second pair cost decision')
    check(prep['default_off'] is True and prep['dispatch_allowed'] is False, 'GPU preparation held/default off')
    check(old['worker_arguments'][-6:] == ['--profile','--profile-rank','2','--profile-repetition','1','--profile-shapes']
          and prep['worker_arguments'] == old['worker_arguments'][:-6], 'Only all six profiler argument tokens removed; original warmup/update/state capture unchanged')
    check({k:v for k,v in prep['qualification_gates'].items() if k != 'performance'} ==
          {k:v for k,v in old['qualification_gates'].items() if k != 'performance'}, 'Every original operation/full-update/quality/no-physics qualification gate unchanged')
    decision = prep['unprofiled_performance_decision']
    check(sha(decision['path']) == decision['sha256'] and decision['decision'] == read(decision['path'])['next_bounded_decision'],
          'Exact actual profiled gain and numerical-drift bounded unprofiled decision pinned')
    cpu_path = HERE/(PREFIX+'readout-preparation-v1.json')
    cpu = read(cpu_path)
    check(cpu['budget'] == {'CPU':47,'threads':1,'RAM_GiB':2,'worker_seconds':110,'external_seconds':120}
          and cpu['operation'] is None and cpu['default_off'] is True and cpu['dispatch_allowed'] is False,
          'Original CPU47/2GiB/110-120s held strict readout')
    check(all(sha(p) == digest for p,digest in cpu['source_sha256'].items()), 'Every prospective CPU source pin current')
    for module in (entry,output):
        previous = sys.argv
        try:
            sys.argv = ['default-off']
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                module.main()
            check(json.loads(stream.getvalue()) == {'status':'DEFAULT_OFF','GPU_calls':0},
                  'Actual default-off parser: ' + module.__name__)
        finally:
            sys.argv = previous
    parser_jobs = []
    for mode in ('control','retain'):
        label = 'sft31_packed_gpu_retention_'+mode+'_resume_20261008_v6'
        t = prep['queue_templates'][label]
        old_t = old['queue_templates'][label[:-1]+'5']
        check({k:v for k,v in t.items() if k not in ('label','command','timeout_seconds','kind','diagnostic_timing')} ==
              {k:v for k,v in old_t.items() if k not in ('label','command','timeout_seconds','kind','diagnostic_timing')}
              and t['timeout_seconds'] == 630 and t['kind'] == 'performance' and t['diagnostic_timing'] is False, 'Original exact queue resources plus630s: '+mode)
        check(output.expected_binding(mode) == {'preparation':str(entry.PREP),'admitted_plan':str(entry.ADMITTED),
              'manifest':str(HERE/(PREFIX+mode+'-manifest-v1.json')),
              'job':str(worker.prior.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label)},
              'Exact prospective GPU and offline readout binding: '+mode)
        check(read(HERE/(PREFIX+mode+'-manifest-preparation-v1.json'))['prospective_manifest'] == t,
              'Exact held prospective manifest: '+mode)
        parser_jobs.append(t['command'][1:])
    # Reuse original mathematical checks. Only new admission/archive/cap/path
    # metadata is executed against clearly synthetic local fixtures here.
    with tempfile.TemporaryDirectory(prefix='sft31-whole-job-cap-proof-') as directory:
        base = Path(directory)
        review = base/'review.json'
        write(review, {'CPU_fixture_only':True})
        plan_path = base/'plan.json'
        plan = {**copy.deepcopy(prep),'default_off':False,'dispatch_allowed':True,
                'root_source_admission':{'path':str(review),'sha256':sha(review)},
                'source_sha256':{**prep['source_sha256'],str(entry.PREP):sha(entry.PREP),str(review):sha(review)}}
        write(plan_path, plan)
        saved_admitted = entry.ADMITTED
        entry.ADMITTED = plan_path
        try:
            check(entry.admission(plan_path) == plan, 'Actual original admission accepts declared whole-job policy and exact closure')
            for name, mutate in (
                    ('undeclared601s', lambda p:p['budget'].update(worker_seconds=601)),
                    ('lost source', lambda p:p['source_sha256'].pop(str(Path(worker.__file__).resolve()))),
                    ('extra waiver', lambda p:p.update(waive_gpu_cap=True))):
                bad = copy.deepcopy(plan)
                mutate(bad)
                plan_path.write_text(json.dumps(bad))
                reject('Actual admission rejects '+name, lambda:entry.admission(plan_path))
            plan_path.write_text(json.dumps(plan,indent=2)+'\n')
            for mode in ('control','retain'):
                label = 'sft31_packed_gpu_retention_'+mode+'_resume_20261008_v6'
                job = base/label
                job.mkdir()
                (job/'sources').mkdir()
                manifest = copy.deepcopy(plan['queue_templates'][label])
                closure = {**plan['source_sha256'],str(plan_path):sha(plan_path)}
                manifest['source_sha256'] = closure
                write(job/'job.json',manifest)
                for path,digest in closure.items():
                    (job/'sources'/digest).write_bytes(Path(path).read_bytes())
                command = [x.replace('{output}',str(job/'worker')) for x in manifest['command']]
                launch = {'job_sha256':sha(job/'job.json'),'source_sha256':closure,'command':command,'gpus':list(range(6))}
                receipt = {'command':command,'label':label,'gpus':list(range(6)),'exit_code':0,'reason':'completed',
                           'timed_out':False,'wall_seconds':562.3674965009996}
                write(job/'launch.json',launch)
                write(job/'receipt.json',receipt)
                mf_path = base/(mode+'-manifest.json')
                write(mf_path,manifest)
                binding = {'preparation':str(entry.PREP),'admitted_plan':str(plan_path),'manifest':str(mf_path),'job':str(job)}
                check(output.actual_job(binding)[1] == manifest, 'Original actual archive contract accepts synthetic630s bounded metadata: '+mode)
                receipt['exit_code'] = 1
                (job/'receipt.json').write_text(json.dumps(receipt))
                reject('Original strict readout rejects failed receipt: '+mode,lambda:output.actual_job(binding))
        finally:
            entry.ADMITTED = saved_admitted
    # Installed launcher parser is exercised without importing its framework.
    from argparse import ArgumentParser, REMAINDER
    from enum import Enum
    installed = worker.prior.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch'
    run_source, actions, enum_source = installed/'distributed/run.py',installed/'distributed/argparse_util.py',installed/'numa/binding.py'
    namespace = {'ArgumentParser':ArgumentParser,'REMAINDER':REMAINDER,'Enum':Enum,'__name__':'installed_parser_metadata_only'}
    exec(compile(actions.read_text(),str(actions),'exec'),namespace)
    enum_node = next(n for n in ast.parse(enum_source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='AffinityMode')
    exec(compile(ast.Module(body=[enum_node],type_ignores=[]),str(enum_source),'exec'),namespace)
    namespace['_AffinityMode'] = namespace['AffinityMode']
    parser = next(n for n in ast.parse(run_source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='get_args_parser')
    exec(compile(ast.Module(body=[parser],type_ignores=[]),str(run_source),'exec'),namespace)
    for mode, argv in zip(('control','retain'),parser_jobs):
        parsed = namespace['get_args_parser']().parse_args(argv)
        check(parsed.training_script == str(Path(worker.__file__).resolve()) and parsed.nproc_per_node == '6'
              and parsed.training_script_args == ['--run','--plan',str(entry.ADMITTED),'--mode',mode,'--output','{output}'],
              'Installed launcher preserves separator and all current arguments: '+mode)
    check(not any(n.startswith(('torch','numpy','triton','transformers')) for n in sys.modules),'No framework/model/GPU imports')
    paths = [Path(__file__),Path(worker.__file__),Path(reader.__file__),entry.PREP,cpu_path,audit_path,
             run_source,actions,enum_source,*[HERE/(PREFIX+mode+'-manifest-preparation-v1.json') for mode in ('control','retain')]]
    result = {'status':'PASS','check_count':len(checks),'checks':checks,'source_sha256':{str(p):sha(p) for p in paths},
              'resources':{'CPU':47,'threads':1,'RAM_cap_GiB':2,'seconds':time.monotonic()-began,
                           'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'framework_imports':0,'GPU_calls':0},
              'scope':'New unprofiled performance kind and exact metadata source/inverse/admission/archive/parser checks only. Synthetic archive positives are not actual GPU completion. Original operation, numerical, full-state and all-six real ownership proofs reused without rerunning.',
              'GPU_qualification':False,'training_or_quality_qualification':False,'automatic_promotion':False}
    destination = HERE/(PREFIX+'CPU-proof-v1.json')
    write(destination,result)
    print(json.dumps({'status':'PASS','check_count':len(checks),'proof':str(destination),'sha256':sha(destination),'resources':result['resources']}))


if __name__ == '__main__':
    main()
