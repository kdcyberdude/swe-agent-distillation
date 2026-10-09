"""Default-off independent raw-block readout of retained GELU forward timing."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

from e2b_fused_norm_timing_readout_resume_20261008 import require, read, sha, snapshot, archived
from e2b_gelu_product_timing_resume_20261008 import accuracy_gate, KERNEL_SHA, FIXTURE_SHA, SHAPE

HERE = Path(__file__).resolve().parent
BASIS = HERE / 'e2b_paired_mul_timing_readout_resume_20261008.py'
BASIS_SHA = '778806184cb97cef16684d9cdcd40e075a989701e5b8f27950613c868e2fac6b'
CAPS = {'0':64, '1':2048, '2':64, '3':64, '4':2048, '5':64}
RESOURCES = {'cpu_threads':2, 'worker_threads':1, 'max_ram_gib':4, 'timeout_seconds':180,
    'worker_timeout_seconds':170, 'per_device_wall_seconds':90, 'max_gpu_memory_mib':CAPS}


def device_reader():
    # Reuse the independently tested raw event/wall accounting with two operands.
    raw = BASIS.read_text(); require(sha(BASIS) == BASIS_SHA, 'Frozen timing reader changed')
    import e2b_paired_mul_timing_readout_resume_20261008 as basis
    import ast
    tree = ast.parse(raw); node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'assess_device')
    class Operands(ast.NodeTransformer):
        def visit_Tuple(self, value):
            if [getattr(n, 'value', None) for n in value.elts] == ['A','U','gZ']:
                return ast.copy_location(ast.parse("('G','U')", mode='eval').body, value)
            return self.generic_visit(value)
    single = ast.Module(body=[Operands().visit(node)], type_ignores=[]); ast.fix_missing_locations(single)
    namespace = dict(basis.__dict__); exec(compile(single, str(BASIS) + ':GELU-forward-operands', 'exec'), namespace)
    return namespace['assess_device']


def admit(job, expected):
    manifest, launch, receipt = [read(job / n) for n in ('job.json','launch.json','receipt.json')]
    require(job.name == manifest['label'] == receipt['label'] == expected['label']
            and sha(job / 'job.json') == launch['job_sha256'] == expected['manifest_sha256'], 'Wrong actual timing job')
    require(manifest['kind'] == 'performance' and manifest['diagnostic_timing'] is False
            and manifest['dispatch_allowed'] is True and manifest['automatic_promotion'] is False
            and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6))
            and all(manifest[k] == v for k,v in RESOURCES.items()), 'Exclusive fixed resource protocol differs')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 180, 'Original timing receipt failed')
    require(manifest['source_sha256'] == launch['source_sha256'], 'Actual source closure differs')
    command = [expected['python'],expected['worker'],'--run','--plan',expected['GPU_plan'],'--output','{output}']
    require(manifest['command'] == command and launch['command'] == receipt['command'] ==
            [a.replace('{output}',str(job / 'worker')) for a in command]
            and manifest['decision'] == launch['decision'] == receipt['decision'], 'Actual worker argv/decision differs')
    for path in manifest['source_sha256']: archived(job, manifest, path)
    plan = read(archived(job, manifest, expected['GPU_plan']))
    require(manifest['source_sha256'][expected['GPU_plan']] == expected['GPU_plan_sha256']
            and plan['schema'] == 'e2b_gelu_product_timing_preparation_v1' and plan['dispatch_admitted'] is True
            and plan['automatic_promotion'] is False and plan['resources'] == RESOURCES
            and plan['reserved_physical_GPUs'] == list(range(6)) and plan['execution_order'] == [4,1]
            and plan['device_capabilities'] == {'4':[8,9], '1':[12,0]}
            and plan['max_allocator_GiB'] == 1.5 and plan['CPU_affinity_mode'] == 'inherit_queue_exact_two'
            and plan['ABBA_schedule'] == ['native','candidate','candidate','native']
            and plan['ABBA_cycles'] == 3 and plan['iterations_per_block'] == 128 and plan['warmups_per_arm'] == 4,
            'Prospective complete API/source/geometry protocol differs')
    require(manifest['source_sha256'] == {**plan['source_sha256'],expected['GPU_plan']:expected['GPU_plan_sha256']}
            and manifest['source_sha256'][expected['worker']] == expected['worker_sha256']
            and manifest['source_sha256'][plan['kernel']] == KERNEL_SHA
            and plan['fixture']['sha256'] == FIXTURE_SHA, 'Source or input substitution')
    require(launch['uuids'] == plan['uuids'] and len(set(plan['uuids'])) == 6
            and launch['environment']['CUDA_VISIBLE_DEVICES'].split(',') == plan['uuids']
            and launch['environment']['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
            and all(launch['environment'][k] == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
            and len(launch['cores']) == len(set(launch['cores'])) == 2, 'Actual architecture/math CPU environment differs')
    require(accuracy_gate(plan) == plan['accuracy_admissions'], 'Both numerical prerequisites required')
    return manifest, launch, receipt, plan


def analyze(job, expected):
    manifest, launch, receipt, plan = admit(job, expected); worker = job / 'worker'
    result = read(worker / 'gelu-product-timing.json'); runtime = read(worker / 'gelu-product-timing-runtime.json')
    require(result['schema'] == 'e2b_gelu_product_complete_timing_v1'
            and result['status'] == 'CONTROLLED_OPERATION_TIMING_COMPLETED'
            and result['kernel_sha256'] == KERNEL_SHA and result['fixture_sha256'] == FIXTURE_SHA
            and result['plan_sha256'] == expected['GPU_plan_sha256']
            and result['accuracy_prerequisite'] == plan['accuracy_admissions']
            and result['reserved_physical_GPUs'] == list(range(6)) and result['execution_order'] == [4,1]
            and result['training_calls'] == 0 and result['automatic_promotion'] is False
            and result['Torch_version'] == plan['torch_version'] and result['Torch_commit'] == plan['torch_commit']
            and result['Torch_threads'] == result['Torch_interop_threads'] == 1
            and result['Triton_version'] == plan['triton_version'], 'Complete result/runtime scope differs')
    require(runtime['schema'] == 'e2b_gelu_product_timing_runtime_v1' and runtime['status'] == 'COMPLETED'
            and runtime['automatic_promotion'] is False and runtime['devices'] == result['devices']
            and runtime['snapshot_before'] == result['snapshot_before']
            and runtime['kernel_sha256'] == KERNEL_SHA and runtime['fixture_sha256'] == FIXTURE_SHA, 'Passive runtime differs')
    cpu = result['CPU_resources']
    require(cpu['affinity'] == launch['cores'] and cpu['max_threads'] == 2 and cpu['RAM_cap_GiB'] == 4
            and cpu['worker_timeout_seconds'] == 170 and cpu['per_device_timeout_seconds'] == 90
            and 0 < cpu['wall_seconds'] <= min(170,receipt['wall_seconds'])
            and 0 < cpu['peak_RSS_bytes'] <= 4 * 2**30, 'Complete worker resource gate failed')
    require(result['timing_protocol'] == {'ABBA_schedule':['native','candidate','candidate','native'],
            'iterations_per_block':128,'planned_ABBA_cycles':3,'warmups_per_arm':4,
            'earlystop':'First cycle only, both candidate blocks >1.25*slowest native in BOTH event+wall.'}, 'Actual protocol differs')
    times = [snapshot(result['snapshot_before'], plan, launch['pid'])]; devices = []
    require(len(result['devices']) == 2, 'Both architecture records required')
    reader = device_reader()
    for value, physical in zip(result['devices'], (4,1)):
        times.append(snapshot(value['snapshot_before'], plan, launch['pid']))
        devices.append(reader(value, plan, physical))
        times.append(snapshot(value['snapshot_after'], plan, launch['pid']))
    times.append(snapshot(result['snapshot_after'], plan, launch['pid']))
    require(times == sorted(times) and datetime.fromisoformat(launch['started_utc']) <= times[0]
            and times[-1] <= datetime.fromisoformat(receipt['finished_utc'])
            and sum(v['device_wall_seconds'] for v in devices) <= cpu['wall_seconds'] + 1e-6, 'Exclusive snapshot/lifetime gate failed')
    files = {str(p.relative_to(worker)):p for p in (worker / 'triton-cache').rglob('*') if p.is_file()}
    require(set(files) == set(result['JIT_artifacts']) and files, 'Fresh compiled artifact set differs')
    architectures = []
    import re
    for name, path in files.items():
        value = result['JIT_artifacts'][name]
        require(not path.is_symlink() and sha(path) == value['sha256'] and path.stat().st_size == value['bytes'], 'Compiled bytes differ')
        if name.endswith('.ptx'):
            match = re.search(r'(?m)^\.target (sm_89|sm_120a)$', path.read_text())
            require(match is not None, 'Unexpected compiled architecture')
            architectures.append(match.group(1))
    require(sorted(architectures) == ['sm_120a','sm_89'] and sum(n.endswith('.cubin') for n in files) == 2, 'Missing/duplicate architecture binaries')
    return {'schema':'e2b_gelu_product_complete_timing_readout_v1','status':'CONTROLLED_COMPONENT_TIMING_ADMITTED',
        'job':str(job),'devices':devices,'GPU_job_receipt':receipt,'both_architectures_complete_API_gain_gate_pass':
            all(v['complete_API_gain_gate_pass'] for v in devices), 'complete_API':'native gelu(tanh) A then A*U versus fused forward; fresh A/Z and per-call packing',
        'numerical_admissions_reused':plan['accuracy_admissions'],'raw_event_and_wall_summaries_independently_recomputed':True,
        'kernel_sha256':KERNEL_SHA,'fixture_sha256':FIXTURE_SHA,'GPU_plan_sha256':expected['GPU_plan_sha256'],
        'JIT_architectures':architectures,'autograd_qualified':False,'training_speedup_inferred':False,
        'training_quality_qualified':False,'automatic_promotion':False,'hardware_limit_proven':False,
        'scope':'Retained narrow G/U forward only; no backward, generic shape or distributed training qualification.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path); parser.add_argument('--run',action='store_true'); args = parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_admitted':False,'GPU_calls':0,'Torch_imported':'torch' in sys.modules})); return
    require(args.plan and args.output and not args.output.exists() and len(os.sched_getaffinity(0)) == 2, 'Admitted plan/fresh output/two CPUs required')
    began = time.monotonic(); signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU120s'))); signal.alarm(120)
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    plan = read(args.plan); require(plan['schema'] == 'e2b_gelu_product_timing_CPU_plan_v1' and plan['dispatch_admitted'] is True, 'CPU root admission required')
    for p,h in plan['source_sha256'].items(): require(sha(p) == h, 'Frozen reader source changed: ' + p)
    report = analyze(Path(plan['job']),plan['expected'])
    report['CPU'] = {'wall_seconds':time.monotonic()-began,'RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'affinity':sorted(os.sched_getaffinity(0)),'Torch_imported':'torch' in sys.modules,'GPU_calls':0}
    require(report['CPU']['wall_seconds'] <= 120 and report['CPU']['RSS_bytes'] <= 2*2**30 and not report['CPU']['Torch_imported'], 'CPU cost/import gate failed')
    with args.output.open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    signal.alarm(0); print(json.dumps({'status':report['status'],'component_gain':report['both_architectures_complete_API_gain_gate_pass'],'CPU':report['CPU']}))


if __name__ == '__main__': main()
