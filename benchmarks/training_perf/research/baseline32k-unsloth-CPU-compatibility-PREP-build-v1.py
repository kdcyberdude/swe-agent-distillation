"""Bounded metadata review and preparation; does not execute the import screen."""
import ast
from datetime import datetime,timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='baseline32k-unsloth-'

def read(path):
    path=Path(path);assert path.stat().st_size<=2**20
    return json.loads(path.read_text())
def ref(path):
    path=Path(path);assert path.stat().st_size<=2**20
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')

def main():
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    receipt_path=HERE/(PREFIX+'package-install-v3.json');receipt=read(receipt_path)
    manifest_path=HERE/(PREFIX+'isolated-lock-v1-manifest.json');manifest=read(manifest_path)
    runtime_path=HERE/(PREFIX+'persistent-runtime-v1.json');runtime=read(runtime_path)
    ingress_path=HERE/(PREFIX+'wheel-ingress-PREP-v3.json');ingress=read(ingress_path)
    actual=receipt['actual'];expected={k.lower().replace('_','-'):v for k,v in manifest['packages'].items()}
    assert receipt['passed'] and receipt['exit_code']==0 and actual['passed']
    assert len(expected)==101 and actual['installed_packages']==expected
    assert all(r['exit_code']==0 and not r['timed_out'] and not r['log_limit_exceeded'] for r in actual['commands'])
    original_lock=ref(manifest['lock']['path']);effective_lock=ref(ingress['new_lock']['path'])
    assert receipt['lock_SHA256']==runtime['lock_SHA256']==original_lock['sha256']
    assert effective_lock==ingress['new_lock'] and effective_lock['sha256']=='1188de4f707d06b0c13d5b47235034b96d969e10f99714924248045d4a53b5d2'
    installer=importlib.import_module(PREFIX+'package-install-v3')
    assert installer.stage.__globals__['INGRESS']==ingress_path
    assert installer.stage.__globals__['EXPECTED']==ref(ingress_path)['sha256']
    assert installer.scope['run'].__globals__['stage_ingress'] is installer.stage
    assert installer.scope['RECEIPT']==receipt_path
    assert ref(HERE/(PREFIX+'package-install-v3.py'))['sha256']==receipt['source_SHA256']
    assert ref(runtime_path)['sha256']==receipt['runtime_SHA256'] and runtime['container_id']==receipt['container_id']
    assert ingress['transition_source_inverse']['passed'] and ingress['transition_source_inverse']['all101_versions_unchanged']
    assert ingress['preserved']['no_new_artifact_hashes_allowed'] and ingress['preserved']['vllm_excluded']
    assert ingress['proposed_in_container_sync'][-1]=='/env/receipts/requirements-v3.txt'
    assert '--require-hashes' in ingress['proposed_in_container_sync'] and '--torch-backend' not in ingress['proposed_in_container_sync']
    worker=HERE/(PREFIX+'CPU-compatibility-v1.py');controller=HERE/(PREFIX+'CPU-compatibility-controller-v1.py')
    checks=[]
    for path in (worker,controller):
        run=subprocess.run([sys.executable,'-B',str(path)],capture_output=True,text=True,timeout=5)
        assert run.returncode==0
        report=json.loads(run.stdout);assert report['default_off'] and report['framework_imports']==report['Docker_calls']==report['GPU_calls']==0
        checks.append(dict(path=str(path),actual_default_off=report))
        compile(ast.parse(path.read_text()),str(path),'exec')
    tree=ast.parse(controller.read_text());supervisor=next(n.value.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='code' for t in n.targets))
    compile(ast.parse(supervisor),'<actual container supervisor>','exec')
    assert 'start_new_session=True' in supervisor and 'child.wait(timeout=45)' in supervisor and 'os.killpg(child.pid,signal.SIGKILL)' in supervisor
    worker_tree=ast.parse(worker.read_text())
    assert any(isinstance(n,ast.ExceptHandler) and isinstance(n.type,ast.Tuple) and [x.id for x in n.type.elts]==['TimeoutError','InterruptedError'] and len(n.body)==1 and isinstance(n.body[0],ast.Raise) for n in ast.walk(worker_tree))
    events=dict(line.split() for line in actual['memory_events'].splitlines());assert all(int(events[k])==0 for k in ('oom','oom_kill','oom_group_kill'))
    evidence=[receipt_path,manifest_path,runtime_path,ingress_path,
        HERE/(PREFIX+'wheel-ingress-check-v3.json'),HERE/(PREFIX+'selected-pytorch-wheelhashes-v3.json'),
        HERE/(PREFIX+'package-install-v1.py'),HERE/(PREFIX+'package-install-v2.py'),HERE/(PREFIX+'package-install-v3.py'),
        Path(original_lock['path']),Path(effective_lock['path']),worker,controller,Path(__file__)]
    refs=[ref(path) for path in evidence]
    review_path=HERE/(PREFIX+'install3-independent-review-v1.json')
    review=dict(created_UTC=datetime.now(timezone.utc).isoformat(),passed=True,
        scope='Actual installed metadata/source/lock review only; no framework import or device ABI result.',
        original_receipt=ref(receipt_path),retained_readonly_lock=dict(**original_lock,inside='/input/requirements.lock.txt',meaning='Inherited receipt lock_SHA256 identifies this original readonly bind.'),
        effective_executed_lock=dict(**effective_lock,inside='/env/receipts/requirements-v3.txt',argv=ingress['proposed_in_container_sync'],
            provenance='Actual installer3 private stage/run construction verified; original successful sync/check and exact101 inventory retained.'),
        installed_distribution_count=101,exact_version_inventory_passed=True,vllm_excluded='vllm' not in expected,
        packages=expected,install_seconds=receipt['seconds'],shared_used_bytes=actual['shared_used_bytes'],
        memory_peak_bytes=int(actual['memory_peak']),memory_events=events,GPU_device_exposure=actual['GPU_devices'],
        actual_network_bytes=receipt['actual_network_bytes'],framework_imports_in_this_review=0,
        CPU_import_ABI_qualified=False,CUDA_kernel_ABI_qualified=False,FastModel_loader_qualified=False,
        context32768_ready=False,training_quality_or_convergence_qualified=False,
        checks=checks,actual_supervisor_source_compiled_without_execution=True,deadline_signal_exceptions_rethrown=True,
        evidence=refs)
    write(review_path,review)
    after=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-grpo-TRAIN47-fullcycle-v12/receipt.json'
    closed=read(after);assert closed['finished_utc'] and closed['exit_code']==0
    all_refs=refs+[ref(review_path),ref(after)]
    prep=dict(schema='baseline32k_unsloth_CPU_compatibility_PREP_v1',default_off=True,dispatch_allowed=False,
        created_UTC=datetime.now(timezone.utc).isoformat(),worker=ref(worker),controller=ref(controller),
        installed_runtime=ref(runtime_path),install_review=ref(review_path),after_controlled_cycle_receipt=str(after),
        actual_controlled_cycle_closure=ref(after),source_sha256={r['path']:r['sha256'] for r in all_refs},
        limits=dict(root_CPU=46,inside_CPU=44,worker_alarm_seconds=40,inside_owned_parent_seconds=45,
            root_main_until_seconds=48,root_total_seconds=60,hard_keeper_cgroup_bytes=16*2**30,
            observed_worker_RSS_threshold_bytes=2**30,hard_1GiB_cgroup=False,compact_output_bytes=2**20),
        planned_root_argv=['env','CUDA_VISIBLE_DEVICES=','PYTHONDONTWRITEBYTECODE=1','taskset','-c','46','timeout','65s','uv','run','--offline','--no-project','--python',str(ROOT/'benchmarks/.venv/bin/python'),str(controller),'--run'],
        scope='CPU imports, class availability and tiny CPU tensor/VJP only; no Unsloth import, pretrained model/data or CUDA kernels.',
        current_framework_import_result=None,current_CUDA_kernel_ABI_result=None,performance_or_quality_qualification=False,
        ordering='Root may execute after Task47 actual closure and absence of controlled GPU jobs; only explicitly nonperformance diagnostics may overlap.')
    output=HERE/(PREFIX+'CPU-compatibility-PREP-v1.json');write(output,prep)
    print(json.dumps(dict(passed=True,review=ref(review_path),PREP=ref(output),framework_GPU_Docker_calls=0)))

if __name__=='__main__':main()
