"""One update of per-layer CUDA spans for the unchanged native31 host relay.

Record events around original layer calls, with no synchronization inside an
update. These diagnostic spans include stream waits and cannot promote MFU.
"""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_host_relay_pipeline as parent
    from . import large_sft_current_kernel_profile as validation
except ImportError:
    import large_sft_host_relay_pipeline as parent
    import large_sft_current_kernel_profile as validation

base=parent.base
POLICY=dict(repetition=1,phases=['forward','backward'],all_six_documents=True,
    packets_per_document=32,CUDA_events_only=True,synchronize_inside_update=False,
    tensor_copies=False,arithmetic_changed=False,performance_promotion_allowed=False)


class Timings:
    def __init__(self,torch,states):
        self.torch=torch;self.active=None;self.samples=[];self.restores=[];self.restored=False
        self.indices=[layer.index for layer in states[0].layers]
        assert self.indices and all([layer.index for layer in state.layers]==self.indices for state in states)
        for state in states:
            for layer in state.layers:
                for phase in POLICY['phases']:
                    old=getattr(layer,phase);had=phase in vars(layer);owned=vars(layer).get(phase)
                    def call(*args,_old=old,_phase=phase,_index=layer.index,**kwargs):
                        if self.active is None:return _old(*args,**kwargs)
                        phase,document,start,end=self.active;assert phase==_phase
                        first=self.torch.cuda.Event(enable_timing=True);last=self.torch.cuda.Event(enable_timing=True)
                        first.record();result=_old(*args,**kwargs);last.record()
                        self.samples.append(dict(layer=_index,phase=phase,document=document,start=start,end=end,events=(first,last)))
                        assert len(self.samples)<=384*len(self.indices)
                        return result
                    setattr(layer,phase,call);self.restores.append((layer,phase,had,owned,call))

    def collect(self):
        assert self.active is None and len(self.samples)==384*len(self.indices)
        rows=[]
        for sample in self.samples:
            first,last=sample['events'];assert first.query() and last.query(),'Original update synchronization must precede collection'
            rows.append({**{k:v for k,v in sample.items() if k!='events'},'CUDA_stream_span_seconds':first.elapsed_time(last)/1000})
        self.samples.clear()
        return dict(policy=POLICY,indices=self.indices,samples=rows,
            scope='Original per-layer stream spans, including waits/enqueue gaps; not isolated kernel cost, hardware floor, or an MFU measurement.')

    def restore(self):
        assert self.active is None and not self.restored
        for layer,name,had,old,replacement in reversed(self.restores):
            assert getattr(layer,name) is replacement
            if had:setattr(layer,name,old)
            else:delattr(layer,name)
        self.restores.clear();self.restored=True


class Overlap(parent.Overlap):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.layer_timings=Timings(self.torch,self.states)

    def timed(self,phase,document,start,end,operation,*args):
        timing=self.layer_timings
        assert timing.active is None
        if self.repetition==POLICY['repetition'] and phase in POLICY['phases']:
            timing.active=(phase,document,start,end)
        try:return super().timed(phase,document,start,end,operation,*args)
        finally:timing.active=None

    def close(self):
        try:
            result=super().close();assert not self.layer_timings.samples
            return {**result,'per_layer_timing_hooks_restored':True}
        finally:self.layer_timings.restore()


def record_profile(scope):
    if scope['repetition']==POLICY['repetition']:
        assert 'current_layer_profile' not in scope['report']
        scope['report']['current_layer_profile']=scope['execution'].layer_timings.collect()
    parent._worker.__globals__['_record_stage_profile'](scope)


make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,
    'training':SimpleNamespace(**{**vars(parent.make_execution.__globals__['training']),'Overlap':Overlap})},'make_execution')
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,
    '_make_execution':make_execution,'_record_stage_profile':record_profile,'__doc__':__doc__},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def validate_plan(plan):
    reference=plan['current_layer_control_plan'];assert base.sha(reference['path'])==reference['sha256']
    previous=base.read(reference['path'])
    assert plan['checkpoint_identity']==validation.checkpoint.identity(previous['checkpoint_identity'])
    with validation.legacy_mount_validation():parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','current_layer_control_plan','current_layer_profile_policy','checkpoint_identity'}
    assert set(plan)-set(previous)<=changed and all(plan.get(k)==v for k,v in previous.items() if k not in changed)
    assert plan['current_layer_profile_policy']==POLICY and plan['cost']==previous['cost']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return {**plan,'_checkpoint_identity_verified':parent.parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':main()
