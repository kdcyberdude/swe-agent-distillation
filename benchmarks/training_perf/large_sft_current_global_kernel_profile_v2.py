"""Match training's scoped empty-fill policy in the native control profile.

Retain first-warm fill-enabled outputs as an exact control for both operations.
Profile with fill disabled, as in production's global VJP wrapper and token
workers. Restore the incoming setting on all exits; no model formula changes.
"""
from contextlib import contextmanager
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_current_global_kernel_profile as parent
except ImportError:
    import large_sft_current_global_kernel_profile as parent

base=parent.base


@contextmanager
def fill(torch,enabled):
    setting=torch.utils.deterministic;prior=setting.fill_uninitialized_memory
    setting.fill_uninitialized_memory=enabled
    try:yield
    finally:setting.fill_uninitialized_memory=prior


def source():
    old=inspect.getsource(parent.run)
    before='''        for _ in range(2):
            calls.prepare(label);value=calls.call(label);torch.cuda.synchronize()
'''
    after='''        for warm_index in range(2):
            calls.prepare(label)
            with _fill(torch,warm_index==0):value=calls.call(label)
            torch.cuda.synchronize()
'''
    assert old.count(before)==1
    changed=old.replace(before,after,1);assert changed.replace(after,before,1)==old
    return changed


def run(plan,output):
    import torch
    prior=torch.utils.deterministic.fill_uninitialized_memory
    namespace={**vars(parent),'_fill':fill}
    exec(compile(source(),__file__+':warm_true_profile_false','exec'),namespace)
    try:
        with fill(torch,False):namespace['run'](plan,output)
    finally:
        assert torch.utils.deterministic.fill_uninitialized_memory is prior
        path=output/'result.json'
        if path.exists():
            report=base.read(path);report.update(schema='large_sft_current_global_kernel_profile_v2',
                profile_fill_uninitialized_memory=False,first_warm_each_operation_fill_uninitialized_memory=True,
                incoming_fill_setting_restored=True,scope=__doc__)
            base.write(path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
