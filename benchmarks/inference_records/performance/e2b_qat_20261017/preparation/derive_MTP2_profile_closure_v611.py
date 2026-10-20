"""Keep the original MTP2 audit and add strict recorded-window node qualification."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
PREP = HERE/'native_MTP2_graphnode_nsys5_fd_v608'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


def derive(path,target,replacements):
    source=path.read_text();changes=[]
    for old,new in replacements:
        count=source.count(old)
        assert count>0,old
        source=source.replace(old,new);changes.append([old,new,count])
    inverse=source
    for old,new,count in reversed(changes):
        assert inverse.count(new)==count,(new,inverse.count(new),count)
        inverse=inverse.replace(new,old)
    assert inverse==path.read_text()
    ast.parse(source)
    with target.open('x') as stream:stream.write(source)
    return dict(source=str(path),source_sha256=sha(path),target=str(target),
        target_sha256=sha(target),exact_source_inverse=True,changes=changes)


if __name__ == '__main__':
    original=HERE/'retain_and_audit_v502_mtp2.py'
    old=original.read_text()
    native=old[old.index("    native = record / 'vllm_native.log'"):old.index('    policies = []')]
    previous=(HERE/'retain_and_audit_v597_node_profile.py').read_text()
    node=previous[previous.index('    from inference_adk_qat_nsys_nodes import readout'):
                  previous.index("    write(prep/'closed_diagnostic_v597.json', result)")]
    optional='''    for name in ('profiler_done.json','target_done.json'):
        assert read(run/'nsys_capture'/name)['exit_code'] == 0
    wrapper = read(run/'nsys_capture/wrapper_done.json')
    assert wrapper['profiler_exit_code'] == wrapper['native']['exit_code'] == 0
'''
    assert node.count(optional)==1
    node=node.replace(optional,'''    assert read(run/'nsys_capture/profiler_done.json')['exit_code'] == 0
    supervisor_receipts = {}
    for name in ('target_done.json','wrapper_done.json'):
        path = run/'nsys_capture'/name
        supervisor_receipts[name] = dict(present=path.exists(), value=read(path) if path.exists() else None)
        if path.exists():
            value = read(path)
            if name == 'target_done.json':
                assert value['exit_code'] == 0
            else:
                assert value['profiler_exit_code'] == value['native']['exit_code'] == 0
    result['optional_supervisor_receipts'] = supervisor_receipts
''')
    anchor="    assert request['status'] == 200 and begin <= request['at'] < end\n"
    assert node.count(anchor)==1
    node=node.replace(anchor,anchor+'''    timer_binding = read(job/'profile_window_binding.json')
    timer_proof = read(prep/'CPU_profile_window_admission.json')
    timer_source = ROOT/'benchmarks/training_perf/inference_adk_qat_profile_window.py'
    assert timer_binding['original_controller_sha256'] == prepared_spec['profile_controller_source_sha256']
    assert timer_binding['override_source_sha256'] == sha(timer_source) == manifest['source_sha256'][str(timer_source)]
    assert timer_binding['derived_AST_sha256'] == timer_proof['derived_run_AST_sha256']
    assert timer_binding['exact_original_AST_inverse'] and timer_binding['live_module_globals_preserved']
    arm = read(run/'kernel_profile_arm.json')
    schedule = read(run/'kernel_profile_schedule.json')
    assert arm['controller_binding'] == timer_binding
    assert arm['source_sha256'] == sha(timer_source)
    assert arm['offset_seconds'] == 20 and arm['trace_seconds'] == 5
    for key in ('campaign_start_monotonic','start_monotonic','warmup_seconds'):
        assert schedule['window'][key] == window[key]
    assert schedule['target_monotonic'] == request['target_monotonic'] == begin+20
    assert schedule['planned_end_monotonic'] == request['planned_end_monotonic'] == end
    assert request['window_start_monotonic'] == begin
    assert begin+20 <= request['requested_at'] <= begin+22
    assert arm['at'] <= schedule['observed_at'] <= request['requested_at'] <= request['at']
    for name in ('kernel_profile_arm.json','kernel_profile_schedule.json'):
        shutil.copyfile(run/name,record/name)
    shutil.copyfile(job/'profile_window_binding.json',record/'profile_window_binding.json')
    result['recorded_window_profile_binding'] = dict(binding=timer_binding,arm=arm,schedule=schedule,request=request)
''')
    node=node.replace('node_profile_v598.json','node_profile_v611.json')
    target=HERE/'retain_and_audit_v608_node_profile.py'
    proof=derive(original,target,[
        ("version, kind = '502_cache', 'native_MTP2_P32768_CG640_mem97_wm3_fd'",
         "version, kind = '608', 'native_MTP2_graphnode_nsys5_fd'"),
        ('native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache','native_MTP2_graphnode_nsys5_fd_v608'),
        ('closed_audit_v502_cache.json','closed_diagnostic_v608.json'),
        ('retain_and_audit_v502_mtp2_gpu.py','retain_and_audit_v608_gpu.py'),
        (native,"    native = run/'nsys_capture/native.log'\n    assert native.is_file()\n    shutil.copyfile(native,record/'nsys_native.log')\n"),
        ("    preparation = read(prep/'CPU_preparation.json')",
         "    preparation = read(BASE/'preparation/native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/CPU_preparation.json')\n"
         "    assert read(prep/'CPU_preparation.json')['configuration_exact_inverse']\n"
         "    assert read(prep/'CPU_preparation.json')['Docker_bind_exact_inverse']\n"
         "    assert read(prep/'CPU_node_reader_admission.json')['passed']"),
        ('valid_short_screen=not context_failures and not task_errors,','valid_short_screen=False,'),
        ("    write(prep/'closed_diagnostic_v608.json', result)",node+"    write(prep/'closed_diagnostic_v608.json', result)")])
    gpu=HERE/'retain_and_audit_v608_gpu.py'
    gpu_proof=derive(HERE/'retain_and_audit_v502_mtp2_gpu.py',gpu,[
        ('native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache','native_MTP2_graphnode_nsys5_fd_v608'),
        ('closed_audit_v502_cache.json','closed_diagnostic_v608.json'),
        ('per_gpu_work_v502_cache.json','per_gpu_work_v608.json')])
    failure=HERE/'retain_and_audit_v612_node_failure.py'
    failure_proof=derive(HERE/'retain_and_audit_v599_node_failure.py',failure,[
        ('native_current_graphnode_nsys5_fd_v597','native_MTP2_graphnode_nsys5_fd_v608'),
        ('closed_failure_v599.json','closed_failure_v612.json'),
        ('retain_and_audit_v597_node_profile.py','retain_and_audit_v608_node_profile.py')])
    write(PREP/'closure_derivation_v611.json',dict(passed=True,positive=proof,per_gpu=gpu_proof,
        failure=failure_proof,original_capture_inside_measured_interval_guard_preserved=True,
        original_work_clock_source_context_preemption_task_and_MTP2_witness_guards_preserved=True,
        optional_receipt_scope='Original validated546 and failed597 supervisor sources are identical. '
            'Normal server/container teardown does not emit target_done/wrapper_done. Require profiler_done0 '
            'and controller0; verify optional receipts if present and report absence. This does not relax capture timing/work.',
        diagnostic_only=True))
    gpu_job=read(PREP/'job.json')
    old_cpu=read(HERE/'native_current_graphnode_nsys5_fd_v597/closure_job_v598.json')
    sources={**old_cpu['source_sha256'],**gpu_job['source_sha256'],
        **{str(path):sha(path) for path in (Path(__file__),target,gpu,failure,
            PREP/'job.json',PREP/'closure_derivation_v611.json')}}
    for version,script,label in [('611',target,'closure'),('612',failure,'failure')]:
        job=deepcopy(old_cpu)
        command=list(job['command']);command[command.index('--script')+1]=str(script)
        job.update(label=f'adk-e2b-qat-MTP2-node-{label}-CPU-20261020-v{version}',command=command,
            source_sha256=sources,decision='CPU2/8GiB/300s after terminal GPU608. Preserve every completed/partial attempt. '
                'Strict original MTP2 work/source/witness/FD/resource/context/preemption and actual5s node/clock/window gates; '
                'timer arm/schedule/native binding verified. Diagnostic only; failure path makes no validity/quality/performance claim.')
        write(PREP/f'{label}_job_v{version}.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(sources),CPU_enqueued=False)))
