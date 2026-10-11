"""Reuse actual early-native API proof, then exercise sampled cache-budget closure."""
import os
import inspect
from pathlib import Path
import resource
import tempfile
import time
from types import SimpleNamespace
prior=__import__('baseline32k-large-grpo-native-first-layer-CPUproof-v2')
runtime=__import__('baseline32k-large-grpo-native-first-layer-runtime-v3')
controller=__import__('baseline32k-large-grpo-native-first-layer-controller-v3')
root=__import__('baseline32k-large-grpo-native-first-layer-root-v3')
def main():
    start=time.monotonic()
    temporary=tempfile.TemporaryDirectory(prefix='native-aux-budget-early-proof-')
    proofroot=SimpleNamespace(**{k:v for k,v in vars(root).items() if not k.startswith('__')})
    proofroot.__file__=root.__file__
    proofroot.PROOF=Path(temporary.name)/'early-API-proof.json'
    namespace=dict(vars(prior),runtime=runtime,controller=controller,root=proofroot,__file__=__file__)
    source=inspect.getsource(prior.main)
    before='==runtime.prior.engine_options()'
    after='==runtime.prior.prior.engine_options()'
    runtime.require(source.count(before)==1,'One cache-route wrapper level in engine-option source proof')
    fixture_before='runtime.write(runtime.FIXTURE,fixture)'
    fixture_after="(runtime.require(runtime.read(runtime.FIXTURE)==fixture,'Immutable exact prior CPU fixture') if runtime.FIXTURE.exists() else runtime.write(runtime.FIXTURE,fixture))"
    adapted=source.replace(before,after,1).replace(fixture_before,fixture_after,1)
    runtime.require(adapted.replace(after,before,1).replace(fixture_after,fixture_before,1)==source,
        'Only proof route depth and retained immutable fixture reuse change; early API checks retained')
    exec(compile(adapted,str(Path(__file__).resolve())+':original_early_API_checks','exec'),namespace)
    namespace['main']()
    proof=runtime.read(proofroot.PROOF);temporary.cleanup()
    with tempfile.TemporaryDirectory(prefix='native-aux-budget-CPUproof-') as temp:
        output=Path(temp);(output/'cache').mkdir();(output/'cache/a').write_bytes(b'ab')
        with controller.cache_budget(output,budget=8,interval=.01):time.sleep(.03)
        runtime.require(runtime.read(output/'cache-budget-closure.json')['observer_stopped'],'Actual watchdog natural closure')
    with tempfile.TemporaryDirectory(prefix='native-aux-budget-reject-CPUproof-') as temp:
        output=Path(temp);(output/'cache').mkdir();(output/'cache/a').write_bytes(b'123456789')
        try:
            with controller.cache_budget(output,budget=8,interval=.01):time.sleep(.2)
        except RuntimeError:pass
        else:raise AssertionError('Actual sampled budget failed to reject')
        runtime.require(runtime.read(output/'cache-budget-exceeded.json')['observed_overshoot_bytes']==1
            and runtime.read(output/'cache-budget-closure.json')['observer_stopped'],'Budget failure durable before unwind; owned observer stopped')
    runtime.require(controller.native_execute.__code__ is controller.prior.execute.__code__
        and runtime.run_native.__code__ is runtime.prior.run_native.__code__,'Native ownership/body/terminal code unchanged')
    proof.update(actual_seconds=time.monotonic()-start,sampled_cache_budget_pass_and_reject_verified=True,
        sampled_cache_budget_is_not_hard_filesystem_quota=True,private_cache_budget_bytes=3*2**30,
        preserved_disk_headroom_bytes=8*2**30,source_sha256={str(path):runtime.sha(path) for path in
            (Path(__file__).resolve(),Path(runtime.__file__).resolve(),controller.ENTRY,Path(root.__file__).resolve(),runtime.EARLY_WORKER)})
    runtime.write(root.PROOF,proof);print(runtime.json.dumps(dict(passed=True,proof=root.ref(root.PROOF),seconds=proof['actual_seconds'])))
if __name__=='__main__':main()
