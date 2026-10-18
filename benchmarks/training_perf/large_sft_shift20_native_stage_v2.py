"""Native shifted-range controls with eight CUDA connections before import.

The queue's pinned environment supports NCCL/CUBLAS/PYTORCH variables. Set
CUDA connection knobs through the same PID-preserving bootstrap as the
qualified stage entries; native tensor operations remain inherited.
"""
import argparse
import os
from pathlib import Path
import sys

try:
    from . import large_sft_shift20_native_stage as parent
except ImportError:
    import large_sft_shift20_native_stage as parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=parent.validate_plan(parent.base.read(args.plan))
    assert plan['shift_stage_CUDA_bootstrap_v2'] is True and plan['connections']==8
    if os.environ.get('LARGE_SFT_SHIFT20_CUDA_READY')!='8':
        assert 'torch' not in sys.modules
        env={**os.environ,'CUDA_DEVICE_MAX_CONNECTIONS':'8','CUDA_DEVICE_MAX_COPY_CONNECTIONS':'8',
            'LARGE_SFT_SHIFT20_CUDA_READY':'8','LARGE_SFT_SHIFT20_CUDA_PID':str(os.getpid())}
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],env)
        raise AssertionError('execve returned')
    assert os.getpid()==int(os.environ['LARGE_SFT_SHIFT20_CUDA_PID'])
    assert all(os.environ[k]=='8' for k in ('CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS'))
    parent.run(plan,args.output)
    report=parent.base.read(args.output/'result.json')
    report['shifted_stage_CUDA_bootstrap']=dict(original_PID_preserved=os.getpid(),
        environment={k:os.environ[k] for k in ('CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS')})
    parent.base.write(args.output/'result.json',report)


if __name__=='__main__':main()
