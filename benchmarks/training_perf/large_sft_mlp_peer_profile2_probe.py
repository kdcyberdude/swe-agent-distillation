"""Retain one CPU/CUDA trace of unchanged local and paired MLP stages."""
import argparse
import inspect
from pathlib import Path
import subprocess
import sys

try:
    from . import large_sft_mlp_peer_transport_probe as parent
except ImportError:
    import large_sft_mlp_peer_transport_probe as parent

base = parent.base


def member(plan,output):
    source = inspect.getsource(parent.run)
    before = '        state.close()\n'
    assert source.count(before) == 1
    after = '''            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as profiler:
                for shared in (False,True):
                    dist.barrier()
                    torch.cuda.synchronize(device)
                    with torch.profiler.record_function('whole_MLP_shared_'+str(shared)):
                        values = stage(shared)
                        torch.cuda.synchronize(device)
                    del values
            profiler.export_chrome_trace(str(output/f'rank{rank}.trace.json'))
        state.close()
'''
    namespace = dict(vars(parent))
    exec(compile(source.replace(before,after),__file__+':unchanged_member_with_trace','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true')
    args = parser.parse_args()
    if args.rank:member(base.read(args.plan),args.output)
    else:
        for path,digest in base.read(args.plan)['source_sha256'].items():assert base.sha(path) == digest
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',
            '--nnodes=1','--nproc-per-node=6',__file__,'--rank','--plan',str(args.plan),
            '--output',str(args.output)],check=True,timeout=300)
