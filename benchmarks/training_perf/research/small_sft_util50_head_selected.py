"""Measured pure head batching: four heads on SM89, original one on SM120."""
import importlib.util
from pathlib import Path


def create(torch,*,enabled=False,tile=None):
    path=Path(__file__).with_name('small_sft_util50_head_workspace.py')
    spec=importlib.util.spec_from_file_location('selected_head_workspace',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.create(torch,enabled=enabled,tile=tile,
                         heads=4 if torch.cuda.get_device_capability()[0]==8 else 1)
