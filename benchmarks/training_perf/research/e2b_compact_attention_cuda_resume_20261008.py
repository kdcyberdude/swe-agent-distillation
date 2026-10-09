"""Frozen-library loader for the provisional SM89 compact attention component."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

MODULE_NAME = "e2b_compact_attention_cuda_resume_20261008_v1"
LIBRARY = Path(__file__).resolve().parent / "e2b-compact-attention-cuda-resume-20261008-build-v1" / (MODULE_NAME + ".so")


def load_library(path=LIBRARY):
    spec = spec_from_file_location(MODULE_NAME, str(path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
