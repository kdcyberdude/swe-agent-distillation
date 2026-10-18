import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.training_perf import large_sft_marlin_weight_decode as worker


def test_inverse_tables_match_installed_primary_reference():
    path=Path(__file__).parents[1]/'.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/marlin_utils_test.py'
    tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_weight_perm']
    assert len(nodes)==1
    scope=dict(torch=torch,np=np)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path)+':primary_reference','exec'),scope)
    expected=scope['get_weight_perm'](4,False)
    weights,scales=worker.permutations()
    assert weights==torch.argsort(expected).tolist()
    original=[i+8*j for i in range(8) for j in range(8)]
    assert scales==torch.argsort(torch.tensor(original)).tolist()


def test_invalid_format_offsets_device_and_tables_reject_before_allocation():
    def tensor(original_dtype,original_shape,**changes):
        return SimpleNamespace(**{**dict(is_cuda=True,device=torch.device('cuda',0),dtype=original_dtype,
            shape=original_shape,is_contiguous=lambda:True),**changes})
    for changed in (dict(n=0),dict(k=32),dict(group_n=127),dict(offset=-1),dict(offset=65)):
        with pytest.raises(AssertionError):worker.decode(None,None,(),**{**dict(n=64,k=64,group_n=128),**changed})
    for changed in (dict(is_cuda=False),dict(device=torch.device('cuda',6)),dict(dtype=torch.int64),
        dict(shape=(4,128)),dict(is_contiguous=lambda:False)):
        with pytest.raises(AssertionError):
            worker.decode(tensor(torch.int32,(4,256),**changed),tensor(torch.bfloat16,(2,128)),(),n=64,k=64,group_n=128)
    for changed in (dict(dtype=torch.float32),dict(shape=(1,128)),dict(device=torch.device('cuda',1))):
        with pytest.raises(AssertionError):
            worker.decode(tensor(torch.int32,(4,256)),tensor(torch.bfloat16,(2,128),**changed),(),n=64,k=64,group_n=128)
    with pytest.raises(AssertionError):
        worker.decode(tensor(torch.int32,(4,256)),tensor(torch.bfloat16,(2,128)),
            (tensor(torch.int32,(1023,)),tensor(torch.int32,(64,))),n=64,k=64,group_n=128)
