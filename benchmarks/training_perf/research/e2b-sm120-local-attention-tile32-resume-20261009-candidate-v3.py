"""Private SM120 local candidate; imported only by an explicitly admitted worker."""
import importlib
from importlib.machinery import ModuleSpec
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
PREFIX = "e2b-sm120-local-attention-tile32-resume-20261009-"
_active_calls = None
_interface = None


def private_interface():
    global _interface
    if _interface is None:
        if any(name == "flash_attn" or name.startswith("flash_attn.") for name in sys.modules):
            raise ValueError("Private packet requires a fresh process without ambient FlashAttention imports")
        original = HERE / (PREFIX + "private-v1") / "flash_attn"
        patched = HERE / (PREFIX + "candidate-v3") / "flash_attn/cute"
        for name, paths in (("flash_attn", [original]), ("flash_attn.cute", [patched, original / "cute"])):
            module = types.ModuleType(name)
            module.__path__ = [str(path) for path in paths]
            module.__package__ = name
            module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
            sys.modules[name] = module
        _interface = importlib.import_module("flash_attn.cute.interface")
    return _interface


def attention_forward(module, query, key, value, attention_mask, dropout=0., scaling=None, softcap=None, **kwargs):
    import torch
    tokens = query.shape[-2]
    if (tokens not in (513, 1025) or query.shape != (1, 8, tokens, 256)
            or key.shape != value.shape or key.shape != (1, 1, tokens, 256)
            or any(t.dtype != torch.bfloat16 or t.device != query.device for t in (query, key, value, attention_mask))
            or attention_mask.shape != (1, 1, tokens, tokens) or attention_mask.requires_grad
            or scaling != 1. or dropout != 0. or softcap is not None
            or kwargs.get("sliding_window") != 512 or module.num_key_value_groups != 8
            or torch.cuda.get_device_capability(query.device) != (12, 0)):
        raise ValueError("Private candidate requires retained original local513/local1025 BF16 contract")
    rows = torch.arange(tokens, device=query.device)[:, None]
    columns = torch.arange(tokens, device=query.device)[None, :]
    allowed = (columns <= rows) & (columns > rows - 512)
    expected = torch.where(allowed, 0., torch.finfo(torch.bfloat16).min).to(torch.bfloat16)
    if not bool(torch.equal(attention_mask[0, 0], expected)):
        raise ValueError("Complete original supplied BF16 window mask differs")
    if not all(bool(torch.isfinite(t).all()) for t in (query, key, value)):
        raise ValueError("Represented inputs must be finite")
    if max(float(query.abs().max()), float(key.abs().max())) > 65536.:
        raise ValueError("Represented Q/K exceed retained exact-zero masked-weight domain")
    interface = private_interface()
    if _active_calls is not None:
        _active_calls.append({"Q_shape": list(query.shape), "K_shape": list(key.shape), "V_shape": list(value.shape),
                              "mask_shape": list(attention_mask.shape), "mask_dtype": str(attention_mask.dtype),
                              "head_dim": 256, "GQA_groups": 8, "scale": 1., "dropout": 0., "sliding_window": 512,
                              "full_supplied_mask_verified": True, "finite_domain_verified": True,
                              "forward_tile": [64, 32], "backward_tile": [32, 32], "pack_gqa": False,
                              "logits": "FP32", "P_and_dScore_MMA_operands": "BF16",
                              "shared_KV_accumulation": "FP32 grouped before one BF16 output"})
    # These views and any upstream copies are charged to complete operation cost.
    output, _lse = interface.flash_attn_func(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
                                       softmax_scale=1., causal=True, window_size=(511, 0),
                                       pack_gqa=False, deterministic=False, return_lse=False)
    return output, None
