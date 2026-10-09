"""Default-off four-launch Nsight Compute diagnostic; no new numerical checks."""
import argparse
import hashlib
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_probe_v1 as base

original,HERE,ROOT,UUID = base.original,base.HERE,base.ROOT,base.UUID
PREFIX = 'e2b-attention-bmm-alignment-resume-20261008-compensated-batch-grouped-ncu-'
PREP = HERE/(PREFIX+'preparation-v1.json')
METRICS = ('gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum',
           'lts__t_sectors_op_read.sum','lts__t_sector_hit_rate.pct',
           'sm__throughput.avg.pct_of_peak_sustained_elapsed','sm__warps_active.avg.pct_of_peak_sustained_active')


def qualified_cases(plan):
    link = plan['prior_actual_CPU_audit']
    original.require(original.sha(link['path']) == link['sha256'],'Exact actual CPU source/byte audit')
    audit = original.read(link['path'])
    original.require(audit['status'] == 'ACTUAL_GROUPED8_SOURCE_AND_BYTE_AUDIT_PASS'
        and audit['source_and_archived_inputs_verified'] is True and audit['actual_owned_source_closure_complete'] is True
        and audit['all_declared_arms_byte_regressed'] is True,'Earned exact grouped launch/output qualification')
    cases = base.prior.capture_cases(plan)
    for case,row in zip(cases,audit['cases']):
        selected = 'grouped_M8' if case['name'] == 'forward-AV' else 'grouped_M1'
        original.require(row['name'] == case['name'] and row['exact_output_regression'][selected]['exact_BF16_bytes'] is True
            and row['exact_output_regression']['old_batch_control']['exact_BF16_bytes'] is True,'Only unchanged qualified four profiling arms')
    original.require(len(cases) == len(audit['cases']) == 2,'Both original actual global contractions')
    return cases


def plan_contract(prep,plan):
    original.require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True and plan['hold_reason'] is None
        and set(plan)-set(prep) == {'root_source_admission'},'Explicit root profiling source/resource admission')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_allowed','hold_reason','source_sha256'):
            original.require(plan[key] == value,'Protected profiler contract: '+key)
    original.require(all(plan['source_sha256'].get(p) == h for p,h in prep['source_sha256'].items()),'No prepared profiler source omitted')
    link = plan['root_source_admission']
    original.require(set(link) == {'path','sha256'} and plan['source_sha256'].get(link['path']) == link['sha256'],'Pinned root profiler review')


def patches():
    raw = base.source()
    start,stop = raw.index('            def timing(function):'),raw.index('            torch.cuda.empty_cache()')
    return [
        ('    import torch\n','    import torch\n    from torch.cuda import profiler\n'),
        (raw[start:stop],
         "            selected_M = 8 if case['name'] == 'forward-AV' else 1\n"
         "            arms = (('old_batch_control',lambda: prior.batch_mm(a,b,case['name'])),\n"
         "                    ('grouped_M'+str(selected_M),lambda: grouped_mm(a,b,case['name'],selected_M)))\n"
         "            profiled = []\n"
         "            for arm,function in arms:\n"
         "                warm = function()\n"
         "                torch.cuda.synchronize()\n"
         "                del warm\n"
         "                gate()\n"
         "                profiler.start()\n"
         "                try:\n"
         "                    value = function()\n"
         "                    torch.cuda.synchronize()\n"
         "                    profiled.append(dict(arm=arm,shape=list(value.shape),stride=list(value.stride()),\n"
         "                        dtype=str(value.dtype),complete_output_allocation_inside_profile_range=True))\n"
         "                    del value\n"
         "                finally:\n"
         "                    profiler.stop()\n"
         "                gate()\n"
         "            results.append(dict(name=case['name'],original_capture=case['proof'],actual_heads=list(range(8)),\n"
         "                original_A_metadata=case['tensors']['A'],original_B_metadata=case['tensors']['B'],\n"
         "                selected_GROUP_M=selected_M,profiled_arms=profiled,original_inner_arithmetic_unchanged=True,\n"
         "                numerical_recomputation=False,F64_array_reads=0))\n"
         "            del stored,operands,a,b\n"),
        ("schema='e2b_attention_bmm_alignment_grouped_batch_operation_v1'","schema='e2b_attention_grouped_four_launch_profile_v1'"),
    ]


def source():
    code = base.source()
    for before,after in patches():
        original.require(code.count(before) == 1,'Exact four-launch original envelope seam')
        code = code.replace(before,after,1)
    return code


def inverse(code):
    for before,after in reversed(patches()):
        original.require(code.count(after) == 1,'Exact four-launch original inverse seam')
        code = code.replace(after,before,1)
    return code


def child(plan,output):
    namespace = {**vars(original),'__file__':str(Path(__file__).resolve()),'PREP':PREP,'POLICY':base.POLICY,
        'CONFIG':base.CONFIG,'GROUPS':base.GROUPS,'prior':base.prior,'capture_cases':qualified_cases,
        'plan_contract':plan_contract,'guard_owned_modules':base.prior.prior.capture.guard_owned_modules,
        'grouped_mm':base.grouped_mm,'compiled_metadata':base.compiled_metadata}
    exec(compile(source(),__file__+':four-profile-ranges','exec'),namespace)
    return namespace['run'](plan,output)


def run(plan_path,output):
    began = time.monotonic()
    plan = original.read(plan_path)
    plan_contract(original.read(PREP),plan)
    original.require(os.environ.get('CUDA_VISIBLE_DEVICES') == UUID and len(os.sched_getaffinity(0)) == 1,'One leased G1/CPU')
    for path,digest in plan['source_sha256'].items():original.require(original.sha(path) == digest,'Frozen profiler source/fixture')
    original.require(not output.exists(),'Fresh profiler output required')
    output.mkdir()
    original.write(output/'executed-plan.json',plan)
    tool = plan['external_ncu']
    original.require(str(Path(tool['path']).resolve()) == tool['resolved_path']
        and original.sha(tool['path']) == tool['sha256'] and Path(tool['path']).stat().st_size == tool['bytes'],'Exact external profiler executable')
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases((1,))
    version = subprocess.run([tool['path'],'--version'],capture_output=True,text=True,timeout=10,pass_fds=leases)
    original.write(output/'ncu-version.json',dict(exit_code=version.returncode,stdout=version.stdout,stderr=version.stderr,external_tool=tool))
    original.require(version.returncode == 0,'Installed profiler version query failed')
    executable = plan['executable']
    original.require(Path(sys.executable).resolve() == Path(executable['path']).resolve()
        and original.sha(executable['path']) == executable['sha256'],'Pinned venv profiler target')
    command = [tool['path'],'--profile-from-start','off','--replay-mode','kernel','--cache-control','all',
        '--clock-control','none','--launch-count','4','--metrics',','.join(METRICS),'--page','raw','--csv','--print-units','base',
        '--log-file',str(output/'ncu-metrics.csv'),'--export',str(output/'four-launch-profile'),
        str(executable['path']),str(Path(__file__).resolve()),'--run','--profile-child','--plan',str(plan_path),'--output',str(output/'application')]
    process,error = None,None
    try:
        with (output/'application-stdout.txt').open('xb') as stdout,(output/'application-stderr.txt').open('xb') as stderr:
            process = subprocess.Popen(command,stdout=stdout,stderr=stderr,pass_fds=leases,start_new_session=True)
            process.wait(timeout=min(110,119-(time.monotonic()-began)))
        original.require(process.returncode == 0,'Profiler or instrumented worker failed; retain original logs, no retry/permission bypass')
        runtime = original.read(output/'application/operation-result.json')
        original.require(runtime['completed'] is True and runtime['error'] is None,'Actual instrumented worker closed successfully')
        report = output/'four-launch-profile.ncu-rep'
        original.require(report.is_file() and (output/'ncu-metrics.csv').is_file(),'Actual profiler report and CSV required')
        original.require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) <= 64*2**20,'Bounded profiler artifacts')
    except BaseException as exc:
        error = dict(type=type(exc).__name__,message=str(exc))
        if process is not None and process.poll() is None:
            os.killpg(process.pid,signal.SIGKILL)
            process.wait(timeout=5)
        raise
    finally:
        links = {str(p.relative_to(output)):dict(path=str(p),sha256=original.sha(p),bytes=p.stat().st_size)
            for p in output.rglob('*') if p.is_file()}
        original.write(output/'profile-worker-receipt.json',dict(completed=error is None,error=error,
            command=command,exit_code=process.returncode if process is not None else None,wall_seconds=time.monotonic()-began,
            CPU_affinity=sorted(os.sched_getaffinity(0)),UUID=UUID,inherited_leases=list(leases),
            metrics=list(METRICS),profiled_launch_cap=4,cache_control='all',clock_control='none',replay_mode='kernel',
            artifacts=links,new_F64_contractions=0,F64_array_reads=0,new_numerical_checks=False,
            cold_cache_profile_diagnostic=True,ordinary_warm_timing_or_whole_training_qualification=False,
            external_Nsight_libraries_not_archived=True))
        original.require(time.monotonic()-began <= 120,'Whole profiler controller120s cap')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--profile-child',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.plan and args.output,'Exact admitted profiling plan/fresh output required')
        (child if args.profile_child else run)(args.plan,args.output)
