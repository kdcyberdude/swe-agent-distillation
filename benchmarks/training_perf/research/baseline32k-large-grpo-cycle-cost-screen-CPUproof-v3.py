"""Exercise unchanged controller startup to the CPU-stubbed lease boundary."""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent


def main():
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20)); began=time.monotonic()
    sys.path.insert(0,str(HERE))
    worker=importlib.import_module('baseline32k-large-grpo-cycle-cost-screen-worker-v3')
    controller=importlib.import_module('baseline32k-large-grpo-cycle-cost-screen-controller-v3')
    root=importlib.import_module('baseline32k-large-grpo-cycle-cost-screen-root-v3')
    original_path=HERE/'baseline32k-large-grpo-cycle-controller-v4.py'
    tree=ast.parse(original_path.read_text())
    attributes=sorted({node.attr for node in ast.walk(tree) if isinstance(node,ast.Attribute)
        and isinstance(node.value,ast.Name) and node.value.id=='worker'})
    assert attributes==['AP','ROOT','admission','load','read','require','sha','write']
    assert all(hasattr(worker,name) for name in attributes)
    assert all(callable(getattr(worker,name)) for name in attributes if name not in ('AP','ROOT'))
    assert worker.run.__code__ is worker.prior.run.__code__
    assert controller.main.__code__ is controller.prior.main.__code__
    assert worker.main.__code__ is worker.prior.main.__code__
    assert worker.namespace['screen'] is worker.prior.namespace['screen']
    assert worker.operation is worker.prior.operation and worker.validate_plan is worker.prior.validate_plan
    assert worker.run.__globals__ is worker.namespace and controller.main.__globals__['WORKER']==worker.ENTRY
    for name in ('ENTRY','PREP','AP'):
        assert worker.namespace[name]==getattr(worker,name)
        assert worker.capacity_namespace[name]==getattr(worker,name)
    for name in ('admission','queue_sources','rank_leases','require','read','write','sha'):
        function=getattr(worker,name)
        assert function.__globals__ is worker.capacity_namespace
        assert function.__code__ is worker.prior.capacity_namespace[name].__code__
        assert worker.namespace[name] is function
    assert worker.load is worker.prior.namespace['load']
    assert root.prepare.__code__ is root.prior.prepare.__code__
    assert root.namespace['__import__']('baseline32k-large-grpo-cycle-cost-screen-worker-v1') is worker
    # Actual unchanged controller code. Only admission, CPU/env/AS and the lease endpoint are stubs.
    # No stub conveys authority or simulates a successful lease; execution stops before owner sampling.
    class LeaseBoundary(Exception): pass
    observed=[]
    owner=SimpleNamespace(inherited_leases=lambda GPUs: lease_boundary(GPUs))
    def lease_boundary(GPUs):
        assert GPUs==list(range(6));observed.append('inherited_leases_boundary');raise LeaseBoundary()
    uuids=['CPU_fixture_UUID'+str(i) for i in range(6)]
    def admitted_fixture(path):
        assert path==worker.AP;observed.append('AP3_admission_fixture')
        return dict(GPU_UUIDs=uuids)
    real_spec=importlib.util.spec_from_file_location
    def spec_from_file_location(name,path):
        assert Path(path)==worker.ENTRY
        spec=real_spec(name,path);actual_loader=spec.loader
        def execute(module):
            actual_loader.exec_module(module)
            assert all(hasattr(module,item) for item in attributes)
            module.admission=admitted_fixture
            observed.append('actual_worker3_source_loaded')
        spec.loader=SimpleNamespace(exec_module=execute,create_module=lambda spec:None)
        return spec
    fake_importlib=SimpleNamespace(util=SimpleNamespace(spec_from_file_location=spec_from_file_location,
        module_from_spec=importlib.util.module_from_spec))
    fake_os=SimpleNamespace(environ={'CUDA_VISIBLE_DEVICES':','.join(uuids)},getpid=os.getpid,
        sched_getaffinity=lambda pid:set(range(26)))
    fake_resource=SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS,RLIM_INFINITY=resource.RLIM_INFINITY,
        getrlimit=lambda kind:(resource.RLIM_INFINITY,resource.RLIM_INFINITY))
    names=('e2b_actor_density_v1','e2b_owner_snapshot_v2')
    assert not any(name in sys.modules for name in names)
    sys.modules[names[0]]=owner
    sys.modules[names[1]]=SimpleNamespace(process_identity=lambda *args:None)
    saved_argv,saved_path=list(sys.argv),list(sys.path)
    try:
        with tempfile.TemporaryDirectory(prefix='baseline32k-large-cost-interface-') as temp:
            output=Path(temp)/'actual-original-controller-prefix'
            sys.argv=[str(controller.WORKER),'--run','--output',str(output)]
            main=FunctionType(controller.main.__code__,dict(controller.main.__globals__,
                importlib=fake_importlib,os=fake_os,resource=fake_resource),controller.main.__name__)
            try:main()
            except LeaseBoundary:pass
            else:raise AssertionError('Must stop at the inherited-lease boundary')
            config=worker.read(output/'config.json')
            assert config['controller_pid']==os.getpid() and len(config['token'])==32
            assert list(output.iterdir())==[output/'config.json']
            assert worker.sha(output/'config.json')==hashlib.sha256((output/'config.json').read_bytes()).hexdigest()
    finally:
        sys.argv[:]=saved_argv;sys.path[:]=saved_path
        for name in names:sys.modules.pop(name)
    assert observed==['actual_worker3_source_loaded','AP3_admission_fixture','inherited_leases_boundary']
    for path in (worker.ENTRY,Path(controller.__file__),Path(root.__file__)):
        result=subprocess.run([sys.executable,'-B',str(path)],capture_output=True,text=True,timeout=3)
        assert result.returncode==0 and json.loads(result.stdout)['default_off'] is True
    assert not any(name.split('.')[0] in ('torch','transformers','numpy','pynvml') for name in sys.modules)
    sources=[Path(__file__).resolve(),worker.ENTRY,Path(controller.__file__),Path(root.__file__),
        Path(worker.prior.__file__),Path(controller.prior.__file__),Path(root.prior.__file__),
        HERE/'baseline32k-large-grpo-cycle-cost-screen-worker-v1.py',
        HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v1.py',
        HERE/'baseline32k-large-grpo-cycle-cost-screen-root-v1.py',original_path,
        HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v2.json']
    proof=dict(schema='original_cost_controller_interface_CPUproof_v3',passed=True,
        actual_seconds=time.monotonic()-began,actual_CPU_core=45,RAM_limit_bytes=512*2**20,
        AST_enumerated_complete_worker_interface=attributes,
        unchanged_run_main_arithmetic_and_capacity_lease_code=True,
        exact_ENTRY3_PREP3_AP3_WORKER3_private_namespace_routes=True,
        actual_original_controller_prefix_exercised=True,observed=observed,
        CPU_fixture_stubs=['admission_without_authority','nominal_six_GPU_environment',
            '26_core_controller_contract','uncapped_controller_AS_contract','inherited_lease_boundary_raises'],
        actual_leases_or_owner_sampling_exercised=False,defaultoff_subprocesses_passed=3,
        helper_read_write_sha_exercised_on_temporary_controller_config=True,
        temporary_files_removed=True,authority_AP_queue_minted=False,GPU_framework_calls=0,
        optimizer_steps=0,complete_cycles=0,MFU=None,
        runtime_numerical_performance_quality_qualified=False,
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources})
    output=Path(__file__).with_suffix('.json')
    with output.open('x') as stream:json.dump(proof,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(passed=True,seconds=proof['actual_seconds'],output=str(output),GPU_calls=0)))

if __name__=='__main__':main()
