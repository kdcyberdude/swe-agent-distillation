"""Keep the existing instrumented warmup native; scope measured additions only."""
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
import traceback

from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
import small_sft_native_add_model as parent


def warmup_observer():
    expected = Path(__file__).resolve().parents[1]/'gpu_setup/flops.py'
    return any(type(mode).__name__=='MatrixArithmetic' and mode.phase=='backward'
        and Path(inspect.getfile(type(mode))).resolve()==expected
        for mode in _get_current_dispatch_mode_stack())


@contextmanager
def binding(torch, **options):
    original = torch.autograd.backward
    first = True
    with parent.binding(torch,**options) as state:
        selected = torch.autograd.backward
        state['allocation_policy'] = 'Original MatrixArithmetic warmup stays native; only subsequent uninstrumented backward uses selective output pool. First pool allocation cost remains in measured update.'
        path = Path(options['output'])/f"rank{os.environ.get('LOCAL_RANK','0')}.native-add-pool.json"
        def save():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(state,indent=2)+'\n')
        def backward(*args,**kwargs):
            nonlocal first
            if first:
                if not warmup_observer():
                    raise RuntimeError('Expected original warmup observation before selective storage')
                first = False
                row = dict(completed=False,callback_enabled=False,
                    multithreading_before=torch.autograd.is_multithreading_enabled())
                state['native_warmup'] = row
                save()
                try:
                    result = original(*args,**kwargs)
                    row['completed'] = True
                    return result
                except BaseException as error:
                    row['primary_error'] = type(error).__name__+': '+str(error)
                    row['primary_traceback'] = traceback.format_exc()
                    raise
                finally:
                    row['multithreading_after'] = torch.autograd.is_multithreading_enabled()
                    save()
            if not state['native_warmup']['completed'] or warmup_observer():
                raise RuntimeError('Selective storage requires completed native warmup and uninstrumented backward')
            return selected(*args,**kwargs)
        torch.autograd.backward = backward
        try:
            yield state
        finally:
            assert torch.autograd.backward is backward
            torch.autograd.backward = selected
