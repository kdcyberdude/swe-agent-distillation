"""Stdlib proof of current ownership routes; no real lease or training launch."""
import ast
import contextlib
import copy
from datetime import datetime, timezone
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
import types

import sft31_packed_gpu_retention_sft_v3_resume_20261008 as worker
import sft31_packed_gpu_retention_readout_v3_resume_20261008 as reader
from sft31_packed_gpu_retention_sft_resume_20261008 import HERE, ROOT, require, read, sha, write


def code_contract(code):
    return (code.co_code, tuple(code_contract(x) if isinstance(x,types.CodeType) else x for x in code.co_consts),
            code.co_names,code.co_varnames,code.co_argcount,code.co_kwonlyargcount,code.co_flags)


def main():
    began = time.monotonic()
    require(sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU45/no CUDA')
    require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')), 'One math thread')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU120s')))
    signal.alarm(120)
    checks = []
    def check(value,name):
        require(value,name);checks.append(name)
    def reject(name,call):
        try:call()
        except (ValueError,KeyError):check(True,name)
        else:raise AssertionError('Accepted '+name)
    worker_codes = {k:code_contract(v.__code__) for k,v in vars(worker.prior).items()
                    if isinstance(v,types.FunctionType) and v.__module__ == worker.prior.__name__}
    reader_codes = {k:code_contract(v.__code__) for k,v in vars(reader.prior).items()
                    if isinstance(v,types.FunctionType) and v.__module__ == reader.prior.__name__}
    lock_code = code_contract(worker.lease.ancestor_lock_witness.__code__)
    entry,output = worker.prepared(),reader.prepared()
    for name,routes,function in [('worker',worker.MAIN_ROUTES,worker.ORIGINAL_MAIN),
                                 ('queued ownership metadata',worker.QUEUED_ROUTES,worker.ORIGINAL_QUEUED),
                                 ('reader binding',reader.BINDING_ROUTES,reader.ORIGINAL_BINDING),
                                 ('reader main',reader.MAIN_ROUTES,reader.ORIGINAL_MAIN)]:
        original = inspect.getsource(function);changed = original
        for before,after,count in routes:
            check(changed.count(before) == count and after not in changed,'Exact seam count '+name+': '+before.splitlines()[0])
            changed = changed.replace(before,after)
        inverse = changed
        for before,after,count in reversed(routes):inverse = inverse.replace(after,before)
        check(inverse == original and ast.dump(ast.parse(inverse)) == ast.dump(ast.parse(original)), 'Exact inverse full body: '+name)
    check(code_contract(worker.lease.ancestor_lock_witness.__code__) == lock_code, 'Original live boot/PID/argv/start/locks/conflict-probe helper unchanged')
    check(all(code_contract(getattr(entry,k).__code__) == v for k,v in worker_codes.items() if k != 'main'), 'All original selected training/source/admission arithmetic bodies unchanged')
    check(all(code_contract(getattr(output,k).__code__) == v for k,v in reader_codes.items() if k not in ('main','pair','expected_binding')), 'Every original gradient/Adam/state/operation/archive function unchanged')
    check(code_contract(reader.ORIGINAL_PAIR.__code__) == reader_codes['pair'], 'Original complete six-rank full-state comparison unchanged')
    prep = read(entry.PREP);old = read(HERE/'sft31-packed-gpu-retention-resume-20261008-preparation-v2.json')
    check(all(prep[k] == v for k,v in old.items() if k not in ('schema','source_sha256','queue_templates')), 'Original objective/current24-CPU/208GiB/330-360s policies exact')
    check(all(prep['source_sha256'].get(p) == digest for p,digest in old['source_sha256'].items()), 'Every previous source pin preserved')
    check(all(sha(p) == digest for p,digest in prep['source_sha256'].items()), 'Every new prospective GPU source pin current')
    check(prep['default_off'] is True and prep['dispatch_allowed'] is False,'New GPU packet remains held/default off')
    cpu_path = HERE/'sft31-packed-gpu-retention-sft-readout-resume-20261008-preparation-v3.json'
    cpu = read(cpu_path);old_cpu = read(HERE/'sft31-packed-gpu-retention-sft-readout-resume-20261008-preparation-v2.json')
    check(all(cpu[k] == v for k,v in old_cpu.items() if k not in ('schema','source_sha256','command','expected_result')), 'Original CPU47/one-thread/2GiB/110-120s readout policies exact')
    check(all(sha(p) == digest for p,digest in cpu['source_sha256'].items()), 'Every new prospective CPU source pin current')
    for module in (entry,output):
        previous = sys.argv
        try:
            sys.argv = ['default-off'];stream = io.StringIO()
            with contextlib.redirect_stdout(stream):module.main()
            check(json.loads(stream.getvalue()) == {'status':'DEFAULT_OFF','GPU_calls':0},'Real default-off parser '+module.__name__)
        finally:sys.argv = previous
    parser_jobs = []
    for mode in ('control','retain'):
        label = 'sft31_packed_gpu_retention_'+mode+'_resume_20261008_v4';t = prep['queue_templates'][label]
        old_t = old['queue_templates'][label[:-1]+'3']
        check({k:v for k,v in t.items() if k not in ('label','command')} == {k:v for k,v in old_t.items() if k not in ('label','command')},'Exact original queue resources/environment '+mode)
        check(t['command'][3] == '--' and t['command'][4] == str(Path(worker.__file__).resolve())
              and t['command'][t['command'].index('--plan')+1] == str(entry.ADMITTED), 'Current torchrun separator/worker/plan '+mode)
        check(read(HERE/('sft31-packed-gpu-retention-resume-20261008-'+mode+'-manifest-preparation-v3.json'))['prospective_manifest'] == t,'Exact held prospective manifest '+mode)
        check(output.expected_binding(mode) == {'preparation':str(entry.PREP),'admitted_plan':str(entry.ADMITTED),
              'manifest':str(HERE/('sft31-packed-gpu-retention-resume-20261008-'+mode+'-manifest-v4.json')),
              'job':str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label)},'Exact CPU new ownership binding '+mode)
        parser_jobs.append(t['command'][1:])
    # Execute the current queued wrapper on raw temporary archival metadata.
    # Only its final live-lock primitive and affinity are stubbed here. That
    # primitive's real installed-torchrun boundary is reused from the pinned
    # proof below, and all six real witnesses are required by the actual reader.
    with tempfile.TemporaryDirectory(prefix='sft31-retention-owner-proof-') as temp:
        base = Path(temp);review = base/'review.json';write(review,{'CPU_fixture_only':True})
        plan_path = base/'plan.json'
        plan = {**copy.deepcopy(prep),'default_off':False,'dispatch_allowed':True,
                'root_source_admission':{'path':str(review),'sha256':sha(review)},
                'source_sha256':{**prep['source_sha256'],str(entry.PREP):sha(entry.PREP),str(review):sha(review)}}
        original_admitted = entry.ADMITTED;entry.ADMITTED = plan_path
        write(plan_path,plan)
        try:
            check(entry.admission(plan_path) == plan,'Actual original admission accepts current ancestor preparation and exact root closure')
            for name,mutate in [('budget',lambda p:p['budget'].update(CPU_threads=26)),
                                 ('source',lambda p:p['source_sha256'].update({str(worker.LEASE_SOURCE):'0'*64})),
                                 ('extra gate',lambda p:p.update(waive_source_ownership=True))]:
                bad = copy.deepcopy(plan);mutate(bad);plan_path.write_text(json.dumps(bad))
                reject('Current actual admission rejects '+name,lambda:entry.admission(plan_path))
            plan_path.write_text(json.dumps(plan,indent=2)+'\n')
            mode='control';label='sft31_packed_gpu_retention_'+mode+'_resume_20261008_v4'
            # Keep the current exact executable, worker, mode and plan argv.
            plan['queue_templates'][label]['command'][7]=str(plan_path)
            plan_path.write_text(json.dumps(plan,indent=2)+'\n')
            job = base/'benchmarks/results/training_perf/gpu_queue/jobs'/label;job.mkdir(parents=True)
            (job/'sources').mkdir()
            manifest = copy.deepcopy(plan['queue_templates'][label])
            closure = {**plan['source_sha256'],str(plan_path):sha(plan_path)}
            manifest['source_sha256']=closure
            write(job/'job.json',manifest)
            for path,digest in closure.items():(job/'sources'/digest).write_bytes(Path(path).read_bytes())
            launch = {'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'pid':700001,
                      'job_sha256':sha(job/'job.json'),'gpus':list(range(6)),'uuids':plan['GPU_UUIDs'],
                      'environment':{'CUDA_VISIBLE_DEVICES':','.join(plan['GPU_UUIDs'])},'source_sha256':closure,'cores':list(range(24)),
                      'command':[x.replace('{output}',str(job/'worker')) for x in manifest['command']]}
            write(job/'launch.json',launch)
            old_queue_module = sys.modules.get('gpu_queue');old_os=worker.lease.os;old_lock=worker.lease.ancestor_lock_witness
            captures=[]
            def capture(actual_launch,command,wanted):
                captures.append((actual_launch,command,wanted))
                return {'CPU_fixture_only':True}
            queue_module=types.ModuleType('gpu_queue');queue_module.ROOT=base;queue_module.LAB=base/'lab';queue_module.UUIDS=plan['GPU_UUIDs']
            sys.modules['gpu_queue']=queue_module
            worker.lease.os=types.SimpleNamespace(sched_getaffinity=lambda _:set(range(24)))
            worker.lease.ancestor_lock_witness=capture
            try:
                witness=worker.queued_leases(job/'worker',plan,plan_path,worker.__file__,mode)
                check(witness['CPU_fixture_only'] is True and len(captures) == 1 and len(captures[0][2]) == 7
                      and captures[0][1] == launch['command'] and witness['resource_projection']['cpu_threads'] == 24,
                      'Actual routed queued wrapper preserves all source/archive/command/UUID/resource gates before unchanged seven-lock primitive')
                for name,mutate in [('CPU26',lambda j,l:l.update(cores=list(range(26)))),
                                     ('wrong source closure',lambda j,l:l['source_sha256'].update({str(worker.__file__):'0'*64})),
                                     ('wrong UUID',lambda j,l:l['uuids'].__setitem__(0,'foreign')),
                                     ('wrong diagnostic resource',lambda j,l:j.update(max_ram_gib=209)),
                                     ('lost separator',lambda j,l:j['command'].remove('--'))]:
                    bad_j,bad_l=copy.deepcopy(manifest),copy.deepcopy(launch);mutate(bad_j,bad_l)
                    (job/'job.json').write_text(json.dumps(bad_j));bad_l['job_sha256']=sha(job/'job.json')
                    (job/'launch.json').write_text(json.dumps(bad_l))
                    reject('Current queued wrapper rejects '+name,lambda:worker.queued_leases(job/'worker',plan,plan_path,worker.__file__,mode))
                (job/'job.json').write_text(json.dumps(manifest,indent=2)+'\n');launch['job_sha256']=sha(job/'job.json')
                (job/'launch.json').write_text(json.dumps(launch,indent=2)+'\n')
                digest=closure[str(Path(worker.__file__).resolve())];(job/'sources'/digest).write_text('corrupted')
                reject('Current queued wrapper rejects corrupted executed worker archive',lambda:worker.queued_leases(job/'worker',plan,plan_path,worker.__file__,mode))
                (job/'sources'/digest).write_bytes(Path(worker.__file__).read_bytes())
            finally:
                worker.lease.os=old_os;worker.lease.ancestor_lock_witness=old_lock
                if old_queue_module is None:del sys.modules['gpu_queue']
                else:sys.modules['gpu_queue']=old_queue_module
            # Independently exercise the offline reader's strict witness checks.
            from gpu_queue import LAB, UUIDS
            boot_seconds=int(next(line.split()[1] for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime ')))
            ticks=int((time.time()-boot_seconds)*os.sysconf('SC_CLK_TCK'))
            launch['started_utc']=datetime.fromtimestamp(boot_seconds+ticks/os.sysconf('SC_CLK_TCK'),timezone.utc).isoformat()
            (job/'launch.json').write_text(json.dumps(launch,indent=2)+'\n')
            descriptors={str(LAB/'lease.lock'):{'fd':10,'mode':'READ','device':1,'inode':1,'lock':'lock: FLOCK ADVISORY READ'},
                         **{str(LAB/'gpu-leases'/(UUIDS[i]+'.lock')):{'fd':11+i,'mode':'WRITE','device':1,'inode':2+i,
                                                                'lock':'lock: FLOCK ADVISORY WRITE'} for i in range(6)}}
            source_digest=worker.routed(worker.ORIGINAL_QUEUED,worker.QUEUED_ROUTES,dict(vars(worker.lease)))[1]
            interpreter=Path(manifest['command'][0]).open().readline().strip()[2:]
            value={'schema':'e2b_queue_ancestor_lease_witness_v1','launch_PID':launch['pid'],'launch_start_ticks':ticks,
                   'boot_id':launch['boot_id'],'rank_PID':700101,'ancestry':[
                       {'pid':700101,'ppid':launch['pid'],'pgrp':700101,'session':700101,'start_ticks':ticks+1,'state':'R'},
                       {'pid':launch['pid'],'ppid':1,'pgrp':launch['pid'],'session':launch['pid'],'start_ticks':ticks,'state':'S'},
                       {'pid':1,'ppid':0,'pgrp':1,'session':1,'start_ticks':1,'state':'S'}],
                   'lease_descriptors':descriptors,'conflict_probes_blocked':7,'duplicate_lease_acquisition':False,
                   'source_closure_exact':True,'entry_sha256':sha(worker.__file__),'plan_sha256':sha(plan_path),
                   'job_sha256':launch['job_sha256'],'launch_sha256':sha(job/'launch.json'),'launch_argv':[interpreter,*launch['command']],
                   'queued_wrapper_source_sha256':source_digest,
                   'ownership_scope':'Seven OFD FLOCKs on exact direct torchrun ancestor; no rank-local inherited FD claim',
                   'resource_projection':{k:manifest[k] for k in ('cpu_threads','worker_threads','max_ram_gib','timeout_seconds','max_gpu_memory_mib')}}
            startup={'rank':0,'mode':mode,'rank_PID':value['rank_PID'],'framework_imports':0,'GPU_calls':0,
                     'entry_sha256':sha(worker.__file__),'original_worker_sha256':worker.SOURCE_SHA,
                     'lease_helper_sha256':worker.LEASE_SHA,'plan_sha256':sha(plan_path),'queue_ancestor_lease_witness':value}
            old_binding=output.expected_binding;output.expected_binding=lambda _: {'admitted_plan':str(plan_path)}
            try:
                reader.ancestor_contract(value,startup,0,mode,plan,manifest,job,launch)
                check(True,'Actual offline strict witness body accepts explicit current-boot synthetic metadata control')
                for name,mutate in [('foreign boot',lambda v,s:v.update(boot_id='foreign')),
                                     ('missing seventh lock',lambda v,s:v['lease_descriptors'].pop(next(iter(v['lease_descriptors'])))),
                                     ('wrong lock mode',lambda v,s:v['lease_descriptors'][next(iter(v['lease_descriptors']))].update(mode='WRITE')),
                                     ('unprobed lock',lambda v,s:v.update(conflict_probes_blocked=6)),
                                     ('reacquired lease',lambda v,s:v.update(duplicate_lease_acquisition=True)),
                                     ('wrong direct parent',lambda v,s:v['ancestry'][0].update(ppid=800002)),
                                     ('stale PID epoch',lambda v,s:v.update(launch_start_ticks=ticks-10000)),
                                     ('different live argv',lambda v,s:v['launch_argv'].append('foreign')),
                                     ('wrong source fork',lambda v,s:v.update(queued_wrapper_source_sha256='0'*64)),
                                     ('CPU26 projection',lambda v,s:v['resource_projection'].update(cpu_threads=26)),
                                     ('false rank-local helper',lambda v,s:s.update(lease_helper_sha256='0'*64)),
                                     ('rank CUDA before witness',lambda v,s:s.update(GPU_calls=1))]:
                    bad_v,bad_s=copy.deepcopy(value),copy.deepcopy(startup);mutate(bad_v,bad_s)
                    reject('Strict all-rank witness rejects '+name,lambda:reader.ancestor_contract(bad_v,bad_s,0,mode,plan,manifest,job,launch))
            finally:output.expected_binding=old_binding
        finally:entry.ADMITTED=original_admitted
    # Current installed parser AST only; no whole framework import under2GiB.
    from argparse import ArgumentParser, REMAINDER
    from enum import Enum
    installed=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch'
    run_source=installed/'distributed/run.py';actions=installed/'distributed/argparse_util.py';enum_source=installed/'numa/binding.py'
    namespace={'ArgumentParser':ArgumentParser,'REMAINDER':REMAINDER,'Enum':Enum,'__name__':'installed_parser_metadata_only'}
    exec(compile(actions.read_text(),str(actions),'exec'),namespace)
    enum_node=next(n for n in ast.parse(enum_source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='AffinityMode')
    exec(compile(ast.Module(body=[enum_node],type_ignores=[]),str(enum_source),'exec'),namespace);namespace['_AffinityMode']=namespace['AffinityMode']
    parser=next(n for n in ast.parse(run_source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='get_args_parser')
    exec(compile(ast.Module(body=[parser],type_ignores=[]),str(run_source),'exec'),namespace)
    for mode,argv in zip(('control','retain'),parser_jobs):
        parsed=namespace['get_args_parser']().parse_args(argv)
        check(parsed.training_script == str(Path(worker.__file__).resolve()) and parsed.nproc_per_node=='6'
              and parsed.training_script_args == ['--run','--plan',str(entry.ADMITTED),'--mode',mode,'--output','{output}'], 'Installed parser retains -- and every exact current argument '+mode)
    proof_path=HERE/'e2b-sft-critical-path-profile-resume-20261008-lease-CPU-proof-v2.json';proof=read(proof_path)
    check(sha(proof_path)=='782ee41d488a6a74a69342281667f16f24a9b8af6ac390d29ef7fc08f9d8e848'
          and proof['status']=='PASS' and proof['check_count']==18 and proof['actual_torchrun_boundary'] is True,'Pinned actual installed torchrun FD-loss/ancestor-lock proof reused')
    successful=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_critical_path_profile_resume_20261008_v3'
    actual_receipt=read(successful/'receipt.json')
    check(actual_receipt['exit_code']==0 and actual_receipt['reason']=='completed'
          and all(read(successful/('worker/critical-profile-runtime-rank'+str(r)+'.json'))['lease_provenance']['conflict_probes_blocked']==7 for r in range(6)), 'Actual successful all-six smallSFT ancestor capture archive reused, not earlier v2 failure')
    check(not any(n.startswith(('torch','numpy','triton','transformers')) for n in sys.modules),'Stdlib metadata proof imports no framework/model/CUDA')
    paths=[Path(__file__),Path(worker.__file__),Path(reader.__file__),worker.SOURCE,reader.SOURCE,worker.LEASE_SOURCE,
           entry.PREP,cpu_path,proof_path,run_source,actions,enum_source,
           *[HERE/('sft31-packed-gpu-retention-resume-20261008-'+mode+'-manifest-preparation-v3.json') for mode in ('control','retain')]]
    result={'status':'CURRENT24_CPU_ANCESTOR_SOURCE_ARCHIVE_AND_STRICT_READER_METADATA_PROVED','checks':checks,'check_count':len(checks),
            'source_sha256':{str(p):sha(p) for p in paths},
            'resources':{'CPU':45,'threads':1,'RAM_cap_GiB':2,'seconds':time.monotonic()-began,
                         'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'framework_imports':0,'GPU_calls':0},
            'new_tests_scope':'Synthetic temporary archival metadata and strict offline witness negatives only; final live FLOCK primitive/affinity stubbed in the new current-argv positive. Original primitive unchanged and real torchrun/all-six archive evidence reused. No new real lease or model launch.',
            'reused_actual_lease_CPU_proof':{'path':str(proof_path),'sha256':sha(proof_path)},
            'reused_successful_all_six_profile_job':str(successful),'rank_local_inherited_lease_FDs_claimed':False,
            'GPU_qualification':False,'training_or_quality_qualification':False,'automatic_promotion':False}
    path=HERE/'sft31-packed-gpu-retention-resume-20261008-CPU-proof-v5.json';write(path,result)
    print(json.dumps({'status':result['status'],'checks':len(checks),'proof':str(path),'sha256':sha(path),'resources':result['resources']}))


if __name__=='__main__':main()
