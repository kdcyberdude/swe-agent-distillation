"""Default-off exact native generation profiler helper; no framework imports here."""
import hashlib
from pathlib import Path
import time

PROFILER_SOURCE_SHA='2e7e248cba6f46787aeb693cd3fb82a1328936dc37e41be86a8e490ea1051eb9'

def quant_state_snapshot(torch,model):
    """Read private cached Python metadata only; never invoke quant_state getters."""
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
        scope='Cached Pythonquant-state snapshot inside actual generation TextModel.forward return; no property creation, Tensorvalues/copy or route execution. Kernelroute still requires actualtrace.')

def bind_generation_profile(torch,model,result,trace_path):
    """One isolated diagnostic only; install after preheldout, before training entry."""
    import inspect
    actual_source=Path(inspect.getfile(torch.profiler.profile))
    assert hashlib.sha256(actual_source.read_bytes()).hexdigest()==PROFILER_SOURCE_SHA, 'Actual profiler source identity differs'
    owners=[m for m in model.modules() if m.__class__.__name__=='Gemma4TextModel'];assert len(owners)==1
    owner=owners[0];original_forward=owner.forward;original_generate=model.generate
    profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,profile_memory=False,with_stack=False,with_flops=False)
    state=dict(attempted=False,active=False,calls=[],restored=False,inner_forward_restored=False,soft_stop_seconds=30,maximum_calls=32,
        diagnostic_only=True,scope='Native first training-generation trace including prefill/compile/decode. Stop after at most32 completed model calls or first return after30s. Profiler has overhead and may synchronize; no controlled throughput/MFU promotion.')
    state.update(profiler_source_sha256=PROFILER_SOURCE_SHA,record_shapes=False,profile_memory=False,with_stack=False,with_flops=False,quant_state_snapshots={},quant_state_snapshot_scope='First returned TextModel call and final threshold-matched returned call inside activegeneration only; if generation ends early last threshold snapshot remainsunknown.')
    result['generation_profile']=state
    def restore_inner():
        if state['inner_forward_restored']:
            assert owner.forward is original_forward
            return
        assert owner.forward is observed_forward
        owner.forward=original_forward;state['inner_forward_restored']=True
    def restore():
        if state['restored']:return
        if state['active']:stop()
        restore_inner()
        # Called by worker terminalfinally AFTER Unsloth's temporary clone CM exits.
        assert model.generate is observed_generate
        model.generate=original_generate;state['restored']=True
    def stop():
        if not state['active']:return
        state['active']=False
        try:profiler.stop()
        finally:restore_inner()
        profiler.export_chrome_trace(str(trace_path))
        size=trace_path.stat().st_size;state['trace_bytes']=size
        assert 0<size<=16*2**20, 'Retain oversize trace as failed capture; never silently truncate'
    def observed_forward(*args,**kwargs):
        if not state['active']:return original_forward(*args,**kwargs)
        started=time.monotonic_ns();value=original_forward(*args,**kwargs)
        shapes={k:list(v.shape) for k,v in kwargs.items() if k in ('input_ids','inputs_embeds','attention_mask','position_ids') and hasattr(v,'shape')}
        cache=kwargs.get('past_key_values');layers=getattr(cache,'layers',None)
        state['calls'].append(dict(start_ns=started,end_ns=time.monotonic_ns(),input_shapes=shapes,
            cache_class=type(cache).__module__+'.'+type(cache).__qualname__ if cache is not None else None,
            cache_layer_classes=[type(x).__name__ for x in layers] if isinstance(layers,(list,tuple)) else None,
            offloading=getattr(cache,'offloading',None),scope='Python shapes/classes only; no tensor.item/copy; preparation shape does not prove all native body work.'))
        final=len(state['calls'])>=32 or time.monotonic()-state['began']>=30
        if len(state['calls'])==1:state['quant_state_snapshots']['first']=quant_state_snapshot(torch,model)
        if final:state['quant_state_snapshots']['last']=quant_state_snapshot(torch,model)
        if final:stop()
        return value
    def observed_generate(*args,**kwargs):
        if state['attempted']:return original_generate(*args,**kwargs)
        state.update(attempted=True,active=True,began=time.monotonic())
        try:
            profiler.start()
            return original_generate(*args,**kwargs)
        finally:
            if state['active']:stop()
    owner.forward=observed_forward;model.generate=observed_generate
    return restore

if __name__=='__main__':
    print('{"default_off":true,"GPU_framework_Docker_AP_calls":0,"dispatch_allowed":false}')
