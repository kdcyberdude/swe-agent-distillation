"""Six-rank first-forward-only sharing; require exact local replay and gX.

The helper uses its original native kernels. Forward arithmetic differences
need fixed FP64 gates; no backward work moves. No model/MFU qualification.
"""
import argparse
import inspect
from pathlib import Path
import subprocess
import sys

try:
    from . import large_sft_mlp_peer_transport_probe as parent
    from . import large_sft_mlp_forward_peer as peer
except ImportError:
    import large_sft_mlp_peer_transport_probe as parent
    import large_sft_mlp_forward_peer as peer

base = parent.base


def source():
    original = inspect.getsource(parent.run)
    hooks = '''                def hook(kind):
                    def capture(incoming):
                        with torch.no_grad():
                            check('VJP_'+kind,incoming@weights[kind],incoming.double()@weights[kind].double())
                    return capture
                gate.register_hook(hook('gate'))
                up.register_hook(hook('up'))
                y.register_hook(hook('down'))
'''
    seams = (
        ('        do_audit = audit and value.shape[1] == peer.ROWS and torch.is_grad_enabled()\n',
         '        do_audit = audit and value.shape[1] == peer.ROWS and not torch.is_grad_enabled()\n'),
        (hooks,''),
        ("                assert row['finite'] and relative <= .005,row\n",
         "                assert row['finite'] and relative <= (.002 if name == 'first_Y' else 0),row\n"
         "                if name != 'first_Y':assert row['unequal_BF16_elements'] == 0,row\n"),
        ("        assert len(checks) == (0 if state.sender else 36)\n",
         "        assert len(checks) == (0 if state.sender else 3*peer.ROWS//1024)\n"),
        ("                mean_speedup=sum(control)/sum(candidate),actual_MLP_input=False,\n",
         "                mean_speedup=sum(control)/sum(candidate),actual_MLP_input=False,\n"
         "                first_forward_only=True,backward_migration_admitted=False,\n"))
    changed = original
    for before,after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    inverse = changed
    # The empty hook replacement is an intentional deletion, restored by its
    # unique following statement rather than matching every empty string.
    for before,after in reversed(seams):
        if before == hooks:
            anchor = '            pieces.append(y)\n'
            assert inverse.count(anchor) == 1
            inverse = inverse.replace(anchor,hooks+anchor)
        else:inverse = inverse.replace(after,before)
    assert inverse == original
    return changed


def run(plan,output):
    namespace = {**vars(parent),'peer':peer,'__doc__':__doc__}
    exec(compile(source(),__file__+':first_forward_transport','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true')
    args = parser.parse_args()
    if args.rank:run(base.read(args.plan),args.output)
    else:
        for path,digest in base.read(args.plan)['source_sha256'].items():assert base.sha(path) == digest
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',
            '--nproc-per-node=6',__file__,'--rank','--plan',str(args.plan),'--output',str(args.output)],
            check=True,timeout=300)
