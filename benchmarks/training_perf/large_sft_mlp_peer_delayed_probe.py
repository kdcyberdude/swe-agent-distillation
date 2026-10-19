"""Unchanged native MLP operation gates with delayed forward output receive."""
import argparse
from pathlib import Path
import subprocess
import sys
from types import FunctionType

try:
    from . import large_sft_mlp_peer_transport_probe as parent
    from . import large_sft_mlp_peer_delayed_receive as peer
except ImportError:
    import large_sft_mlp_peer_transport_probe as parent
    import large_sft_mlp_peer_delayed_receive as peer

base = parent.base
run = FunctionType(parent.run.__code__,{**vars(parent),'peer':peer},'run')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true')
    args = parser.parse_args()
    if args.rank:run(base.read(args.plan),args.output)
    else:
        for path,digest in base.read(args.plan)['source_sha256'].items():assert base.sha(path) == digest
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',
            '--nnodes=1','--nproc-per-node=6',__file__,'--rank','--plan',str(args.plan),
            '--output',str(args.output)],check=True,timeout=300)
