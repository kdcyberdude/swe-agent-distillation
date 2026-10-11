"""Reuse earned CPU native protocol proof; exercise final controller and cache races."""
import os
from pathlib import Path
import resource
import tempfile
import time
controller=__import__('baseline32k-large-grpo-native-first-layer-controller-v4')
root=__import__('baseline32k-large-grpo-native-first-layer-root-v4')
runtime=controller.runtime
def main():
    require=runtime.require
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45/no CUDA metadata proof')
    start=time.monotonic();earned=runtime.read(root.prior.PROOF)
    require(earned['passed'] and earned['GPU_framework_calls']==0,'Earned actual early-native API/protocol proof')
    for path,digest in earned['source_sha256'].items():require(runtime.sha(path)==digest,'Earned proof source remains unchanged')
    for name in ('validate','source_admission','leases','cleanup_rpc','native_execute','execute','main'):
        require(getattr(controller,name).__code__ is getattr(controller.prior,name).__code__
            and getattr(controller,name).__globals__ is vars(controller),'Actual unchanged controller method routed to final namespace')
    require(controller.cache_budget.__wrapped__.__code__ is controller.prior.cache_budget.__wrapped__.__code__,
        'Only metadata scan handles disappearing compiler temporary files')
    value=dict(runtime.read(root.prior.runtime.PREP),controller=str(controller.ENTRY))
    value['source_sha256']=dict(value['source_sha256'],**{str(controller.ENTRY):runtime.sha(controller.ENTRY)})
    controller.validate(value)
    saved=dict(os.environ)
    with tempfile.TemporaryDirectory(prefix='native-aux-budget-final-') as temp:
        output=Path(temp)
        rpc,identity=controller.environment(output)
        require(os.environ['VLLM_CACHE_ROOT']==str(output/'cache/vllm')
            and os.environ['TORCHINDUCTOR_CACHE_DIR']==str(output/'cache/inductor')
            and os.environ['CUDA_CACHE_PATH']==str(output/'cache/cuda'),'All fresh auxiliary caches accounted in owned tree')
        controller.cleanup_rpc(rpc,identity)
        (output/'cache/artifact').write_bytes(b'ab')
        with controller.cache_budget(output,budget=8,interval=.01):time.sleep(.03)
        require(runtime.read(output/'cache-budget-closure.json')['observer_stopped'],'Actual natural closure')
        require(controller.cache_bytes(output/'cache/removed-temporary-directory')==(0,0),'Compiler temporary directory disappearance allowed')
        raw=controller.os.scandir
        class VanishedEntry:
            def is_dir(self,**kwargs):return False
            def is_file(self,**kwargs):return True
            def stat(self,**kwargs):raise FileNotFoundError('Actual metadata API race case')
        class Entries:
            def __iter__(self):return iter([VanishedEntry()])
            def __enter__(self):return self
            def __exit__(self,*args):return False
        controller.os.scandir=lambda path:Entries()
        try:require(controller.cache_bytes(output/'cache')==(0,0),'File disappearance between entry and stat allowed')
        finally:controller.os.scandir=raw
    os.environ.clear();os.environ.update(saved)
    with tempfile.TemporaryDirectory(prefix='native-aux-budget-final-reject-') as temp:
        output=Path(temp);(output/'cache').mkdir();(output/'cache/a').write_bytes(b'123456789')
        try:
            with controller.cache_budget(output,budget=8,interval=.01):time.sleep(.2)
        except RuntimeError:pass
        else:raise AssertionError('Sampled budget must reject')
        require(runtime.read(output/'cache-budget-exceeded.json')['observed_overshoot_bytes']==1
            and runtime.read(output/'cache-budget-closure.json')['observer_stopped'],'Actual failure evidence and stopped observer')
    paths=[Path(__file__).resolve(),controller.ENTRY,Path(root.__file__).resolve(),root.prior.PROOF,
        Path(controller.prior.__file__).resolve(),Path(runtime.__file__).resolve()]
    proof=dict(passed=True,checked_at_UTC=runtime.utc(),actual_seconds=time.monotonic()-start,
        CPU_affinity=[45],GPU_framework_calls=0,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        earned_actual_early_native_API_proof={'path':str(root.prior.PROOF),'sha256':runtime.sha(root.prior.PROOF)},
        actual_final_controller_route_and_environment=True,sampled_budget_pass_reject_and_rename_metadata_cases=True,
        cache_watchdog_is_sampled_overshoot_possible=True,native_auxiliary_runtime_executed=False,
        numerical_qualified=False,training_quality_qualified=False,
        source_sha256={str(path):runtime.sha(path) for path in paths})
    runtime.write(root.PROOF,proof);print(runtime.json.dumps(dict(passed=True,proof=root.ref(root.PROOF),seconds=proof['actual_seconds'])))
if __name__=='__main__':main()
