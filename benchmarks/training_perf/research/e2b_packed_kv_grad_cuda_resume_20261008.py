"""Frozen-library binding for the component-only SM89 packed dK/dV kernel."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


MODULE_NAME = "e2b_packed_kv_grad_cuda_resume_20261008_v1"
LIBRARY = Path(__file__).resolve().parent / "e2b-packed-kv-grad-cuda-resume-20261008-build-v1" / (MODULE_NAME + ".so")


def load_library(path=LIBRARY):
    spec = spec_from_file_location(MODULE_NAME, str(path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def packed_gradient(module, matrix, operand, *, operation):
    if operation not in ("dK", "dV"):
        raise ValueError("Select dK or dV")
    return module.gradient(matrix, operand, operation == "dK")
