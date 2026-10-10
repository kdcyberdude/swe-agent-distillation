"""Default-off common-forward and VJP precision seam; caller supplies Torch."""
import ast
import hashlib
import inspect
import linecache
import textwrap
from types import FunctionType, SimpleNamespace

ATTEND_SEAMS = (("q = query[:, start*groups:end*groups].float()",
                 "q = query[:, start*groups:end*groups].to(dtype=_attention_dtype)"),)
FORWARD_SEAMS = (
    ("query.dtype not in (torch.float32, torch.bfloat16)", "query.dtype != _attention_dtype"),
    ("fp_key, fp_value = key.float(), value.float()",
     "fp_key, fp_value = key.to(dtype=_attention_dtype), value.to(dtype=_attention_dtype)"),
)
BACKWARD_SEAMS = (
    ("def backward(ctx, grad_output):",
     "def backward(ctx, grad_output):\n    if grad_output.dtype != _attention_dtype:\n        raise ValueError('Original represented BF16 incoming gradient required')"),
    ("k = key[:, head:head_end, k_start:end].detach().float()",
     "k = key[:, head:head_end, k_start:end].detach().to(dtype=_attention_dtype)"),
    ("v = value[:, head:head_end, k_start:end].detach().float()",
     "v = value[:, head:head_end, k_start:end].detach().to(dtype=_attention_dtype)"),
)


def change(source, seams):
    result = source
    for before, after in seams:
        if result.count(before) != 1 or after in result:
            raise ValueError("Exact current attention precision seam")
        result = result.replace(before, after, 1)
    inverse = result
    for before, after in reversed(seams):
        if inverse.count(after) != 1:
            raise ValueError("Exact precision source inverse")
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError("Whole precision source inverse")
    ast.parse(result)
    return result


def bind(function, seams, overrides):
    original = inspect.unwrap(function)
    source = textwrap.dedent(inspect.getsource(original))
    result = change(source, seams)
    filename = __file__ + ":" + original.__name__ + ":" + hashlib.sha256(result.encode()).hexdigest()
    # Compile real class methods: original strict helper inspects24/28-space
    # nested-grad source, not a dedented standalone surrogate.
    method = result.startswith("@staticmethod\n")
    compiled = "class _PrecisionBody:\n" + textwrap.indent(result, "    ") if method else result
    linecache.cache[filename] = (len(compiled), None, compiled.splitlines(True), filename)
    namespace = {**original.__globals__, **overrides}
    exec(compile(compiled, filename, "exec"), namespace)
    bound = namespace["_PrecisionBody"].__dict__[original.__name__] if method else namespace[original.__name__]
    if isinstance(bound, staticmethod):
        bound = bound.__func__
    return bound


def create(resident, *, enabled=False):
    if enabled is not True:
        raise ValueError("Root must admit the new common-forward/BF16-VJP cohort")
    torch = resident.torch
    if resident.BACKWARD_QUERY_HEAD_CHUNK != 32 or resident._gradient_return_stage != "gpu":
        raise ValueError("Exact current c98 resident R32/GPU-return prerequisite")
    ledger = {"forward_SDPA_BF16_calls": 0, "nested_SDPA_BF16_calls": 0,
              "incoming_VJP_BF16_hooks": 0}
    class FunctionalProxy:
        def __getattr__(self, name):
            return getattr(torch.nn.functional, name)

        def scaled_dot_product_attention(self, query, key, value, **kwargs):
            if (query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != query.dtype
                    or kwargs["attn_mask"].dtype != torch.bool or kwargs["dropout_p"] != 0
                    or kwargs["is_causal"] is not False):
                raise ValueError("Actual BF16 SDPA operands and original boolean-mask/scalar contract")
            nested = torch.is_grad_enabled()
            output = torch.nn.functional.scaled_dot_product_attention(query, key, value, **kwargs)
            if output.dtype != torch.bfloat16:
                raise ValueError("Actual BF16 efficient SDPA output required")
            ledger["nested_SDPA_BF16_calls" if nested else "forward_SDPA_BF16_calls"] += 1
            if nested:
                def incoming(gradient):
                    if gradient.dtype != torch.bfloat16:
                        raise ValueError("Actual nested BF16 SDPA VJP incoming gradient required")
                    ledger["incoming_VJP_BF16_hooks"] += 1
                    return gradient
                output.register_hook(incoming)
            return output
    class NNProxy:
        functional = FunctionalProxy()
        def __getattr__(self, name):
            return getattr(torch.nn, name)
    class TorchProxy:
        nn = NNProxy()
        def __getattr__(self, name):
            return getattr(torch, name)
    dtype = {"_attention_dtype": torch.bfloat16}
    attend_dtype = {**dtype, "torch": TorchProxy()}
    backward_kernel = SimpleNamespace(**{**vars(resident.kernel),
        "_attend": bind(resident.kernel._attend, ATTEND_SEAMS, attend_dtype)})
    original_forward = resident._ReleasedInputsBackward.forward
    forward_previous = original_forward.__globals__["previous"]
    forward_kernel = SimpleNamespace(**{**vars(forward_previous.prior),
        "_attend": bind(forward_previous.prior._attend, ATTEND_SEAMS, attend_dtype)})
    forward = bind(original_forward, FORWARD_SEAMS, {**dtype,
        "previous": SimpleNamespace(**{**vars(forward_previous), "prior": forward_kernel})})
    backward = bind(resident._ReleasedInputsBackward.backward, BACKWARD_SEAMS,
                    {**dtype, "kernel": backward_kernel})
    cls = type("OwnedBF16AttentionPrecision", (resident._ReleasedInputsBackward,),
               {"forward": staticmethod(forward), "backward": staticmethod(backward)})
    namespace = {**vars(resident), **dtype, "_ReleasedInputsBackward": cls, "kernel": backward_kernel,
                 "_native_order_candidate_source": __file__, "_attention_precision": "BF16",
                 "_precision_common_forward": True, "_precision_forward_kernel": forward_kernel,
                 "_precision_ledger": ledger}
    namespace["tiled_attention_forward"] = FunctionType(resident.tiled_attention_forward.__code__,
        namespace, resident.tiled_attention_forward.__name__, resident.tiled_attention_forward.__defaults__)
    return SimpleNamespace(**namespace)
