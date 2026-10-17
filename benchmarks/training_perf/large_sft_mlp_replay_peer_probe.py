"""Replay-only sharing versus native2048-row4090/native1024-row5090 replay.

Initial forward stays on its original GPU. Original row order and frozen
native kernels remain; remote replay/VJP need all original fixed FP64 gates.
Retained attention inputs are proxies, and this screen admits no model/MFU.
"""
import argparse
import inspect
from pathlib import Path
import subprocess
import sys

try:
    from . import large_sft_mlp_peer_transport_probe as parent
    from . import large_sft_mlp_replay_peer as peer
    from . import large_sft_paired_mlp as paired
except ImportError:
    import large_sft_mlp_peer_transport_probe as parent
    import large_sft_mlp_replay_peer as peer
    import large_sft_paired_mlp as paired

base = parent.base


def source():
    original = inspect.getsource(parent.run)
    seams = [
        ('    import qat_actor_native_marlin_linear_v4 as native\n',
         '    import qat_actor_native_marlin_linear_v4 as native\n'
         '    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin\n'
         '    from torch.utils.checkpoint import checkpoint\n'),
        ('        for part in value.split(1024,dim=1):\n',
         '        rows = 2048 if rank in (2,3,4) and torch.is_grad_enabled() else 1024\n'
         '        for part in value.split(rows,dim=1):\n'),
        ("            activated = torch.nn.functional.gelu(gate,approximate='tanh')\n"
         "            up = native.NativeMarlinFixedBase.apply(part,weights['up'],specs['up'])\n"
         '            hidden = activated*up\n',
         "            up = native.NativeMarlinFixedBase.apply(part,weights['up'],specs['up'])\n"
         "            def product(g,u):return torch.nn.functional.gelu(g,approximate='tanh')*u\n"
         '            hidden = checkpoint(product,gate,up,use_reentrant=False,preserve_rng_state=False) if torch.is_grad_enabled() else product(gate,up)\n'),
        ('        with reuse.sibling_output_reuse(native,True) as (reuse_stats,begin,end):\n',
         '        with _paired.reuse_helper()(native,True) as (reuse_stats,begin,end),_paired.physical_forward(torch,marlin):\n'),
        ("                assert row['finite'] and relative <= .005,row\n",
         "                assert row['finite'] and relative <= (0 if name == 'first_Y' else .002),row\n"
         "                if name == 'first_Y':assert row['unequal_BF16_elements'] == 0,row\n"),
        ('                mean_speedup=sum(control)/sum(candidate),actual_MLP_input=False,\n',
         '                mean_speedup=sum(control)/sum(candidate),actual_MLP_input=False,\n'
         '                initial_forward_native=True,native4090_replay_rows=2048,native5090_replay_rows=1024,\n'),
    ]
    changed = original
    for before,after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(seams):inverse = inverse.replace(after,before,1)
    assert inverse == original, 'Fixed36 forward/VJP FP64 checks/helper, inputs and whole-stage timing preserved'
    return changed


def run(plan,output):
    namespace = {**vars(parent),'peer':peer,'_paired':paired,'__doc__':__doc__}
    exec(compile(source(),__file__+':native_first_and_paired_control','exec'),namespace)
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
