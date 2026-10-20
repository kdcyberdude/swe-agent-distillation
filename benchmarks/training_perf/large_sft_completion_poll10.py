"""Ten-ms measurement-only event observation, with original CUDA/query semantics.

No launch or performance admission. Submission, owning-device selection, queue
limits, errors, completion timestamps and shutdown keep their original code.
Actual credit always uses the later observed timestamp; no interpolation.
"""
import time
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_current_packet_completion as parent
except ImportError:
    import large_sft_current_packet_completion as parent


def sleep(seconds):
    assert seconds==.001,'Original observer polling source changed'
    time.sleep(.010)


clock=SimpleNamespace(monotonic=time.monotonic,sleep=sleep)


class Observer(parent.completion.Observer):
    observe=FunctionType(parent.completion.Observer.observe.__code__,
        {**parent.completion.Observer.observe.__globals__,'time':clock},'observe')


completion=SimpleNamespace(**{**vars(parent.completion),'Observer':Observer})


class Binding(parent.Binding):
    __init__=FunctionType(parent.Binding.__init__.__code__,{**parent.Binding.__init__.__globals__,'completion':completion},'__init__')

    def finish(self):
        return {**super().finish(),'completion_observer_poll_sleep_seconds':.010,
            'measurement_only_poll_delay_changed':True,'inter_GPU_progress_polling_changed':False}
