"""Default-off observer-only derivative of the earned native B1 learner."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import types

HERE=Path(__file__).resolve().parent
OLD=HERE/'baseline32k-large-B1-tail-trim-learner-worker-v1.py'
OLD_SHA='20e5473ca86c3840e75edb8ce73fd948f6ee90c0a77f79a356ff5c3568f791a9'
RENDER_SHA='c9899d3b4712e4a9f42bae17754b19bb69fbe702e70901a82e409d161c614032'


def original():
    path=Path('/input/native-B1-tail-trim-worker-v1.py')
    if not path.exists():path=OLD
    assert hashlib.sha256(path.read_bytes()).hexdigest()==OLD_SHA
    spec=importlib.util.spec_from_file_location('_earned_native_B1_tail_trim_worker',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def transform(source):
    assert hashlib.sha256(source.encode()).hexdigest()==RENDER_SHA
    before="""        with trainer.accelerator.autocast(),trainer.compute_loss_context_manager():loss=trainer.compute_loss(model,inputs,return_outputs=False,num_items_in_batch=None)
        diag_trace.event('native_compute_loss_returned');publish()
        trainer.accelerator.backward(loss)
        synchronize_devices(torch)
        diag_trace.event('native_backward_returned')"""
    after="""        warm_started=time.monotonic()
        diag_trace.event('native_fixture_warmup_begin')
        with trainer.accelerator.autocast(),trainer.compute_loss_context_manager():warm_loss=trainer.compute_loss(model,inputs,return_outputs=False,num_items_in_batch=None)
        diag_trace.event('native_fixture_warmup_loss_returned')
        trainer.accelerator.backward(warm_loss)
        synchronize_devices(torch)
        diag_trace.event('native_fixture_warmup_backward_returned')
        warm_gradients=[param.grad for param in trainable.values() if param.grad is not None]
        assert warm_gradients and all(bool(torch.isfinite(value).all()) for value in warm_gradients)
        warm_nonzero=any(bool((value!=0).any()) for value in warm_gradients)
        assert warm_nonzero and bool(torch.isfinite(warm_loss.detach())) and trainer.optimizer is None
        result['native_learner_warmup']=dict(seconds=time.monotonic()-warm_started,loss=float(warm_loss.detach()),
            finite=True,nonzero_actual_gradient=True,actor_calls=0,optimizer_calls=0,
            scope='One unchanged represented-input native loss/backward warmup, including existing observers and synchronization. No weight update, no RNG reseed, no timing qualification.')
        model.zero_grad(set_to_none=True)
        assert all(param.grad is None for param in trainable.values())
        result['native_learner_warmup']['trainable_gradients_cleared_to_None']=True
        del warm_loss,warm_gradients
        publish()
        diag_trace.event('native_profiled_learner_begin')
        from native_B1_learner_profile import NativeLearnerProfile
        native_profile=NativeLearnerProfile(torch,result,Path('/output/native-B1-learner.trace.json'))
        native_profile.start()
        try:
            with native_profile.phase('native_B1_forward_loss'):
                with trainer.accelerator.autocast(),trainer.compute_loss_context_manager():loss=trainer.compute_loss(model,inputs,return_outputs=False,num_items_in_batch=None)
            diag_trace.event('native_compute_loss_returned');publish()
            with native_profile.phase('native_B1_backward_and_original_sync'):
                trainer.accelerator.backward(loss)
                synchronize_devices(torch)
            diag_trace.event('native_backward_returned')
        except BaseException as native_error:
            native_profile.finish(native_error)
            raise
        else:native_profile.finish()"""
    pairs=[('MAX_SECONDS=600','MAX_SECONDS=420'),('baseline32k_large_B1_tail_trim_learner_actual_v1','baseline32k_large_B1_tail_trim_learner_profile_actual_v1'),(before,after)]
    changed=source
    for a,b in pairs:
        assert changed.count(a)==1,a[:100]
        changed=changed.replace(a,b,1)
    inverse=changed
    for a,b in reversed(pairs):inverse=inverse.replace(b,a,1)
    assert inverse==source
    compile(changed,'<observer-only earned nativeB1 learner>','exec',dont_inherit=True)
    return changed,[dict(before=a,after=b) for a,b in pairs]


def render_worker(size,control=None):
    assert size=='large'
    source,path,changes=original().render_worker(size,control)
    changed,delta=transform(source)
    return changed,path,changes+delta


def worker():
    native=original().original().worker
    assert native.__code__.co_freevars==()
    namespace=dict(native.__globals__,render_worker=render_worker)
    return types.FunctionType(native.__code__,namespace,native.__name__,native.__defaults__,native.__closure__)()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inside',action='store_true')
    if parser.parse_args().inside:raise SystemExit(worker())
    print('{"default_off":true,"framework_GPU_Docker_calls":0}')
