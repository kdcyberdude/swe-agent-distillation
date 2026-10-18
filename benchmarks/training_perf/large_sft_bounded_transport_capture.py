"""Keep CUDA collection continuous; bound CPU/operator annotations to windows."""
from contextlib import contextmanager

try:
    from . import large_sft_resident_transport_profile as parent
except ImportError:
    import large_sft_resident_transport_profile as parent


class Capture(parent.Capture):
    def __init__(self,scope):
        self.torch,self.native=scope['torch'],scope['native'];self.rank=scope['rank']
        self.output=scope['output'];self.original=self.native._native_forward
        self.calls=self.total_calls=self.windows=0;self.restored=self.CPU_enabled=False
        profiler=self.torch.profiler
        self.capture=profiler.profile(activities=[profiler.ProfilerActivity.CPU,profiler.ProfilerActivity.CUDA],
            record_shapes=False,profile_memory=False,with_stack=False)
        def observed(inputs,spec):
            self.total_calls+=1
            if not self.CPU_enabled:return self.original(inputs,spec)
            n,k=spec['group_shape'];m=inputs.numel()//k
            label=f"SFT_Marlin[L={spec['layer']},M={m},N={n},K={k},stem={spec['stem']}]"
            with profiler.record_function(label):result=self.original(inputs,spec)
            self.calls+=1;return result
        self.observed=observed;self.capture.start()
        self.capture.toggle_collection_dynamic(False,[profiler.ProfilerActivity.CPU])
        self.native._native_forward=observed

    @contextmanager
    def CPU_window(self):
        assert not self.CPU_enabled and not self.restored
        activity=[self.torch.profiler.ProfilerActivity.CPU]
        self.capture.toggle_collection_dynamic(True,activity);self.CPU_enabled=True;self.windows+=1
        try:yield
        finally:
            self.CPU_enabled=False;self.capture.toggle_collection_dynamic(False,activity)

    def finish(self):
        assert not self.CPU_enabled and self.windows>0
        result=super().finish()
        return {**result,'bounded_CPU_annotations':True,'CUDA_continuous_for_entire_capture':True,
            'CPU_annotation_windows':self.windows,'total_native_forward_calls':self.total_calls,
            'native_calls_outside_CPU_windows':self.total_calls-self.calls}
