"""Screen the single-pass kernel against the current two-kernel P/dS path."""
import argparse
import inspect
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_score_delta_pack_probe as parent
    from . import large_sft_persistent_score_delta as candidate
except ImportError:
    import large_sft_score_delta_pack_probe as parent
    import large_sft_persistent_score_delta as candidate

base = parent.base


def source():
    original = inspect.getsource(parent.run)
    seams = [
        ("    backend = candidate.bind(torch,plan['build_directory'])\n",
         "    backend = candidate.bind(torch,plan['build_directory'])\n"
         "    current = _current.bind(torch,plan['control_build_directory'])\n"),
        ('        proposed_delta = backend.delta(logits,dp,statistics,start,length)\n'
         '        proposed = backend.pack(logits,dp,statistics,proposed_delta,start,length,True)\n',
         '        proposed_delta,*proposed = backend.fused(logits,dp,statistics,start,length,True)\n'),
        ('        def control():\n'
         '            ph,pl,p = native.pack(logits,start,length,True)\n'
         '            delta = delta_backend.delta(p,dp)\n'
         '            dh,dl = native_ds_pack(torch,p,dp,delta,False,None)\n'
         '            return ph,pl,dh,dl\n',
         '        def control():\n'
         '            delta = current.delta(logits,dp,statistics,start,length)\n'
         '            return current.pack(logits,dp,statistics,delta,start,length,False)\n'),
        ('        def proposed():\n'
         '            delta = backend.delta(logits,dp,statistics,start,length)\n'
         '            return backend.pack(logits,dp,statistics,delta,start,length,False)\n',
         '        def proposed():\n'
         '            return backend.fused(logits,dp,statistics,start,length,False)\n'),
        ("schema='large_sft_score_delta_pack_screen_v1'",
         "schema='large_sft_persistent_score_delta_screen_v1'"),
    ]
    changed = original
    for before,after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(seams):inverse = inverse.replace(after,before,1)
    assert inverse == original, 'All native outputs, fixed FP64 gates and34 cases preserved'
    return changed


def run(plan,output):
    namespace = {**vars(parent),'candidate':candidate,'_current':parent.candidate}
    # The original native delta reference is the grandparent of this candidate.
    namespace['candidate'] = SimpleNamespace(bind=candidate.bind,parent=parent.candidate.parent)
    exec(compile(source(),__file__+':screen_inverse','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
