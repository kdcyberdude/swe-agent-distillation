"""Bounded no-CUDA factory and backend-restoration checks for the dQ experiment."""
import argparse
import json
import os
from pathlib import Path


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    import torch
    import pytest
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    result = pytest.main(['-q','-p','no:cacheprovider',str(Path(__file__).with_name('test_small_sft_dq_lt.py')),
        '--junitxml='+str(args.output/'pytest.xml')])
    assert result==0 and not torch.cuda.is_initialized()
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,CUDA_initialized=False,
        scope='Only dQ call changes in independent head4/head1 native/compressed factories; full score/dK/dV/query schedule and global registry preserved. Process-global preference restoration includes set/operation failures. No CUDA execution, kernel attribution, numerical/performance or model/MFU qualification. Standalone one-worker component only.'),indent=2)+'\n')
