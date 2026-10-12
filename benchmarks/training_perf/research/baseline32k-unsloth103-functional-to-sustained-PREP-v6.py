"""Default-off warmed CUDA-only generation observer; acceptance failure is separate."""
import hashlib
from pathlib import Path
import time

PROFILER_SOURCE_SHA='2e7e248cba6f46787aeb693cd3fb82a1328936dc37e41be86a8e490ea1051eb9'

def quant_state_snapshot(torch,model):
    """Read cached Python slots only, preserving the helper4 metadata contract."""
    rows=[]
    for name,module in model.named_modules():
        fields=vars(module);qs=fields.get('_int4_quant_state')
        if qs is None and module.__class__.__name__!='Int4PackedLinear':continue
        row=dict(module=name,module_class=module.__class__.__name__,module_training=fields.get('training'),quant_state_present=qs is not None)
        if qs is not None:
            assert qs.__class__.__name__=='Int4QuantState'
            row.update(quant_state_training=object.__getattribute__(qs,'training'),layout=object.__getattribute__(qs,'layout'),
                bits=object.__getattribute__(qs,'bits'),dtype=str(object.__getattribute__(qs,'dtype')),
                fast_cache_is_None=object.__getattribute__(qs,'_fast') is None)
        assert len(rows)<1024;rows.append(row)
    return dict(modules=rows,module_count=len(rows),grad_enabled=torch.is_grad_enabled(),
        scope='Cached Python quant-state metadata only; no property creation, Tensor values/copy or actual kernel route claim.')

def bind_generation_profile(torch,model,result,trace_path):
    """First generation only: skip two returned calls, capture up to eight/soft4s."""
    import inspect
    assert hashlib.sha256(Path(inspect.getfile(torch.profiler.profile)).read_bytes()).hexdigest()==PROFILER_SOURCE_SHA
    owners=[m for m in model.modules() if m.__class__.__name__=='Gemma4TextModel'];assert len(owners)==1
    owner=owners[0];original_forward=owner.forward;original_generate=model.generate;profiler=None
    state=dict(attempted=False,capture_attempted=False,active=False,disabled=False,restored=False,inner_forward_restored=False,
        warmup_returns=0,skip_returned_calls=2,calls=[],maximum_calls=8,soft_stop_seconds=4,errors=[],profiling_status='UNKNOWN',
        profiler_stop_confirmed=False,backend_cleanup_status='not_started',trace_exported=False,trace_accepted=False,quant_state_snapshots={},
        profiler_source_sha256=PROFILER_SOURCE_SHA,activities=['CUDA'],record_shapes=False,profile_memory=False,with_stack=False,with_flops=False,
        diagnostic_only=True,scope='Warmed first-training-generation CUDA-only diagnostic. No profiling failure is a native training failure; unsafe CUDA/timeout/ownership errors still propagate. Profiler may synchronize; no controlled MFU or speedup claim.')
    result['generation_profile']=state
    def observer_error(phase,error):
        message=str(error);fatal=isinstance(error,(TimeoutError,MemoryError)) or type(error).__name__=='OutOfMemoryError' or any(text in message.lower() for text in
            ('cuda error:','cuda runtime error','cuda driver error','cuda_error_','cuda out of memory','device-side assert','illegal memory access','misaligned address','cublas_status_','cudnn_status_','nccl error'))
        state['errors'].append(dict(phase=phase,type=type(error).__name__,message=message[:2048],fatal_CUDA_or_bound_error=fatal))
        state['profiling_status']='FAIL'
        if fatal:raise error
    def restore_inner():
        if state['inner_forward_restored']:
            assert owner.forward is original_forward
            return
        assert owner.forward is observed_forward
        owner.forward=original_forward;state['inner_forward_restored']=True
    def stop():
        if not state['active']:return
        state['active']=False
        try:
            try:profiler.stop();state.update(profiler_stop_confirmed=True,backend_cleanup_status='stop_confirmed')
            except Exception as error:
                state['backend_cleanup_status']='unknown_after_stop_error';observer_error('stop',error)
        finally:restore_inner()
        if not state['profiler_stop_confirmed']:return
        try:
            profiler.export_chrome_trace(str(trace_path));state['trace_exported']=True
            state['trace_bytes']=trace_path.stat().st_size
            if not 0<state['trace_bytes']<=16*2**20:
                observer_error('acceptance',AssertionError('Retained trace exceeds unchanged 16MiB acceptance or is empty; never truncate'))
            else:
                state['trace_accepted']=True
                if not state['errors']:state['profiling_status']='PASS'
        except Exception as error:observer_error('export',error)
    def start():
        nonlocal profiler
        state['capture_attempted']=True
        try:
            profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA],record_shapes=False,
                profile_memory=False,with_stack=False,with_flops=False)
            profiler.start();state.update(active=True,began=time.monotonic(),backend_cleanup_status='active')
        except Exception as error:
            state['disabled']=True
            try:observer_error('start',error)
            finally:
                try:
                    if profiler is not None:profiler.stop();state.update(profiler_stop_confirmed=True,backend_cleanup_status='stop_confirmed')
                except Exception as cleanup:
                    state['backend_cleanup_status']='unknown_after_start_cleanup_error';observer_error('start_cleanup',cleanup)
                finally:restore_inner()
    def observed_forward(*args,**kwargs):
        if state['warmup_returns']<2:
            value=original_forward(*args,**kwargs);state['warmup_returns']+=1;return value
        if not state['capture_attempted']:start()
        if not state['active']:return original_forward(*args,**kwargs)
        began=time.monotonic_ns();value=original_forward(*args,**kwargs)
        row=dict(start_ns=began,end_ns=time.monotonic_ns(),native_return_ordinal=2+len(state['calls'])+1)
        state['calls'].append(row)
        try:
            shapes={key:list(v.shape) for key,v in kwargs.items() if key in ('input_ids','inputs_embeds','attention_mask','position_ids') and hasattr(v,'shape')}
            cache=kwargs.get('past_key_values');layers=getattr(cache,'layers',None)
            row.update(input_shapes=shapes,cache_class=type(cache).__module__+'.'+type(cache).__qualname__ if cache is not None else None,
                cache_layer_classes=[type(x).__name__ for x in layers] if isinstance(layers,(list,tuple)) else None,offloading=getattr(cache,'offloading',None))
        except Exception as error:observer_error('forward_metadata',error)
        final=len(state['calls'])>=8 or time.monotonic()-state['began']>=4
        try:
            if len(state['calls'])==1:state['quant_state_snapshots']['first']=quant_state_snapshot(torch,model)
            if final:state['quant_state_snapshots']['last']=quant_state_snapshot(torch,model)
        except Exception as error:observer_error('quant_metadata',error)
        if final:stop()
        return value
    def observed_generate(*args,**kwargs):
        if state['attempted']:return original_generate(*args,**kwargs)
        state['attempted']=True
        try:return original_generate(*args,**kwargs)
        except BaseException as error:
            state['native_generation_exception']=dict(type=type(error).__name__,message=str(error)[:2048])
            if state['active']:
                try:stop()
                except Exception as secondary:
                    state['secondary_cleanup_exception']=dict(type=type(secondary).__name__,message=str(secondary)[:2048])
            raise
        finally:
            if state['active']:stop()
            restore_inner()
    def restore():
        if state['restored']:return
        if state['active']:stop()
        restore_inner()
        # The worker calls this after the actual Unsloth clone context has exited.
        assert model.generate is observed_generate
        model.generate=original_generate;state['restored']=True
    owner.forward=observed_forward;model.generate=observed_generate
    return restore

if __name__=='__main__':
    print('{"default_off":true,"GPU_framework_Docker_AP_calls":0,"dispatch_allowed":false}')
