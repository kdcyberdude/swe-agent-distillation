"""Opt-in, private FA4 SM120 D256 launch configuration; no kernel math edits."""
import ast
import hashlib
from pathlib import Path
from types import ModuleType

INTERFACE_SHA256 = "13979004316b64ee92845f6701e46222044e64836b22540c9c8990a11ec77b40"
UPSTREAM_REVISION = "94e22c906678e5483fa0e9e24d8e787bc2c0ed4c"
FW_OLD = """            if head_dim > 64:
                cfg = FwdConfig(128, 64, True, True)
"""
FW_NEW = """            if head_dim == 256 and head_dim_v == 256:
                cfg = FwdConfig(64, 64, True, True)
            elif head_dim > 64:
                cfg = FwdConfig(128, 64, True, True)
"""
BW_OLD = """        AtomLayoutMSdP = 4
        AtomLayoutNdKV = 4
        AtomLayoutMdQ = 4
        V_in_regs = False
"""
BW_NEW = """        AtomLayoutMSdP = 4
        AtomLayoutNdKV = 4
        AtomLayoutMdQ = 4
        if head_dim == 256 and head_dim_v == 256:
            m_block_size = 32
            n_block_size = 32
            AtomLayoutMSdP = 2
            AtomLayoutNdKV = 2
            AtomLayoutMdQ = 2
        V_in_regs = False
"""
NAMES = ("_get_fwd_config", "_flash_attn_fwd", "_flash_attn_bwd", "FlashAttnFunc", "flash_attn_func")


def configured_source(raw):
    if hashlib.sha256(raw).hexdigest() != INTERFACE_SHA256:
        raise ValueError("Exact pinned FA4 interface required")
    text = raw.decode("utf-8")
    if text.count(FW_OLD) != 1 or text.count(BW_OLD) != 1:
        raise ValueError("Exact original SM120 configuration seams required")
    candidate = text.replace(FW_OLD, FW_NEW).replace(BW_OLD, BW_NEW)
    if candidate.replace(FW_NEW, FW_OLD).replace(BW_NEW, BW_OLD) != text:
        raise ValueError("Launch-configuration inverse must reproduce original source")
    return candidate.encode("utf-8")


def install(module, *, enabled=False):
    """Return a private interface binding after the caller imports the pinned overlay.

    Default-off. Imports, native package files, environment and original function
    pointers are untouched. Original kernel classes/math and public API are reused.
    Only the two configured entry functions and their autograd dispatch are cloned.
    Compilation, represented-input FWD/VJP accuracy and speed remain unverified.
    """
    if enabled is not True:
        raise ValueError("Explicit diagnostic opt-in required")
    source = Path(module.__file__).resolve()
    raw = source.read_bytes()
    tree = ast.parse(configured_source(raw), filename=str(source))
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in NAMES]
    if tuple(node.name for node in nodes) != NAMES:
        raise ValueError("Exact upstream dispatch definitions required")
    for name in ("_get_fwd_config", "_flash_attn_fwd", "_flash_attn_bwd", "flash_attn_func"):
        function = getattr(module, name)
        if function.__globals__ is not module.__dict__ or Path(function.__code__.co_filename).resolve() != source:
            raise ValueError("Imported entry must belong to the pinned interface namespace")
    private = ModuleType(module.__name__ + "._sm120_d256_private")
    private.__dict__.update(module.__dict__)
    private.__name__ = module.__name__ + "._sm120_d256_private"
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source) + ".sm120-d256-config", "exec"), private.__dict__)
    private._flash_attn_fwd.compile_cache = {}
    private._flash_attn_bwd.compile_cache = {}
    private.configuration_evidence = {
        "original_interface_sha256": INTERFACE_SHA256,
        "configured_interface_sha256": hashlib.sha256(configured_source(raw)).hexdigest(),
        "upstream_revision": UPSTREAM_REVISION,
        "scope": "SM120 equal D256 default configuration only; FW64x64, BW32x32/atom2",
        "global_pointers_mutated": False,
        "kernel_math_changed": False,
        "runtime_numerical_and_training_qualification": None,
    }
    return private
