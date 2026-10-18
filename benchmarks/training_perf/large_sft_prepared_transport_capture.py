"""Annotate actual Marlin calls, including grouped replay source copies."""
try:
    from . import large_sft_bounded_transport_capture as parent
except ImportError:
    import large_sft_bounded_transport_capture as parent


def prepared_groups(policy,cache):
    descriptors={}
    for module in policy.modules():
        spec=vars(module).get('_actor_native_marlin_spec')
        if spec is None or spec['output_slice'][0]!=0:continue
        key=spec['path'],tuple(spec['group_stems']),tuple(spec['group_shape'])
        assert key not in descriptors
        descriptors[key]=dict(layer=spec['layer'],stem=spec['stem'],group_shape=tuple(spec['group_shape']))
    groups={}
    for key,((weight,scale),stamps) in cache.values.items():
        identity=id(weight),id(scale)
        assert identity not in groups
        groups[identity]=descriptors[key]
    assert groups
    return groups


class Capture(parent.Capture):
    def __init__(self,scope):
        super().__init__(scope)
        # Grouped source copies bypass _native_forward. Leave that hook pristine
        # and observe the shared apply function they all call instead.
        self.native._native_forward=self.original
        self.marlin=scope['marlin'];self.groups=scope['prepared_projection_groups']
        self.original_apply=self.marlin.apply_gptq_marlin_linear
        def observed(inputs,weight,scale,*args,**kwargs):
            self.total_calls+=1
            if not self.CPU_enabled:return self.original_apply(inputs,weight,scale,*args,**kwargs)
            spec=self.groups[id(weight),id(scale)];n,k=spec['group_shape']
            assert kwargs['output_size_per_partition']==n and kwargs['input_size_per_partition']==k
            assert inputs.shape[-1]==k
            m=inputs.numel()//k
            label=f"SFT_Marlin[L={spec['layer']},M={m},N={n},K={k},stem={spec['stem']}]"
            with self.torch.profiler.record_function(label):
                result=self.original_apply(inputs,weight,scale,*args,**kwargs)
            self.calls+=1;return result
        self.observed_apply=observed;self.marlin.apply_gptq_marlin_linear=observed

    def restore(self):
        assert not self.restored and self.native._native_forward is self.original
        assert self.marlin.apply_gptq_marlin_linear is self.observed_apply
        self.marlin.apply_gptq_marlin_linear=self.original_apply;self.restored=True

    def finish(self):
        return {**super().finish(),'annotation_hook':'marlin.apply_gptq_marlin_linear',
            'native_forward_unmodified':True,'prepared_projection_groups':len(self.groups),
            'actual_apply_hook_restored':self.marlin.apply_gptq_marlin_linear is self.original_apply}
