"""Actual v2 routes/inherited interface proof plus interrupt escape regressions."""
from pathlib import Path
import sys
from types import SimpleNamespace
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v2')
controller=__import__('baseline32k-small-sft-native-early-capture-controller-v2')
prior=__import__('baseline32k-small-sft-native-early-capture-CPUproof-v1')
checks=[]
def check(value,name):worker.require(value,name);checks.append(name)
inherited=worker.observer.private(prior.prove,None,[("worker.PREFIX+name+'-v1.py'","worker.PREFIX+name+'-v2.py'",1)],
    globals_override=dict(worker=worker,controller=controller,check=check,checks=checks))

def prove():
    result=inherited()
    check(worker.admission.__globals__['AP']==worker.AP and worker.admission.__globals__['PREP']==worker.PREP,
        'Actual admission uses AP2/PREP2')
    check(all(getattr(worker.guard,name).__globals__['AP']==worker.AP
        and getattr(worker.guard,name).__globals__['PREP']==worker.PREP
        and getattr(worker.guard,name).__globals__['ENTRY']==worker.ENTRY
        for name in ('rank_leases','queue_sources','review_sources')),'All actual shared lease/source function globals reroute2')
    check(worker.guard.queue_sources.__globals__['review_sources'] is worker.guard.review_sources,
        'Nested queue_sources resolves the cloned review function')
    check(worker.EDITS is worker.prior.EDITS and worker.NATIVE_EDITS is worker.prior.NATIVE_EDITS,
        'Native FW/BW/reset/clip/Adam edits unchanged')
    check(all(getattr(worker.binding.Capture,name) is getattr(worker.binding.prior.Capture,name)
        for name in ('observe','produced','binding','archive_cpu','finish','publish','copy')),
        'All capture/math/frontier bodies unchanged except error override')
    for kind in (TimeoutError,KeyboardInterrupt,SystemExit):
        capture=worker.binding.Capture(SimpleNamespace(),{},Path('/unused'),2,worker.guard)
        error=kind('requested stop')
        try:capture.error(error)
        except BaseException as caught:check(caught is error and not capture.errors,kind.__name__+' direct escape unchanged')
        else:raise AssertionError('Stop exception swallowed')
        capture.copy=lambda tensor,_error=error:(_ for _ in ()).throw(_error)
        position=SimpleNamespace(numel=lambda:1)
        config=SimpleNamespace(is_causal=True,sliding_window=512,_attn_implementation='sdpa')
        try:capture.produced(None,(),dict(config=config,position_ids=position))
        except BaseException as caught:check(caught is error and not capture.errors,kind.__name__+' escapes actual producer catchBaseException')
        else:raise AssertionError('Producer swallowed stop')
    capture=worker.binding.Capture(SimpleNamespace(),{},Path('/unused'),2,worker.guard)
    capture.error(RuntimeError('ordinary archive failure'))
    check(capture.errors[0]['type']=='RuntimeError' and not capture.cpu,'Ordinary RuntimeError remains retained/fail-open')
    check(not any(name in sys.modules for name in ('torch','transformers','safetensors','triton','numpy')),
        'No framework/GPU/payload/authority execution')
    result.update(checks=len(checks),check_names=checks,
        correction='Only deadline/stop escape and v2 routes; inherited all6 native preclip protocol unchanged.')
    return result

if __name__=='__main__':worker.write(worker.HERE/(worker.PREFIX+'CPUproof-v2.json'),prove())
