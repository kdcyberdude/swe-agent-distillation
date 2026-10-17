"""Operation candidate: canonical causal local prefill with bounded key spans.

This is not installed in the actor. The caller must supply one complete,
unpadded self-attention sequence with the original 1024-token causal window.
Keep the actor's head8/query512 partition and efficient SDPA arithmetic; only
exclude keys that the original mask makes invisible to the entire query block.
Numerical identity is not assumed when the SDPA key dimension changes. The GPU
probe explicitly selects EFFICIENT_ATTENTION for both routes.
"""
import ast
from pathlib import Path
import textwrap

CHUNK = 512
WINDOW = 1024
NATIVE = Path(__file__).resolve().parent / 'rl_baselines/qat_attention.py'


def key_span(start, end):
    return max(0, start - WINDOW + 1), end


def native_route(torch, audit):
    """Execute the retained route verbatim without installing global hooks."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    source = NATIVE.read_text()
    install, = [node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == 'install']
    routed, = [node for node in install.body
               if isinstance(node, ast.FunctionDef) and node.name == 'routed']
    namespace = dict(torch=torch, result=audit, CHUNK=CHUNK,
                     SDPBackend=SDPBackend, sdpa_kernel=sdpa_kernel)
    exec(compile(textwrap.dedent(ast.get_source_segment(source, routed)),
                 str(NATIVE) + ':retained_route', 'exec'), namespace)
    return namespace['routed']


def local_prefill(torch, query, key, value):
    if torch.is_grad_enabled():
        raise ValueError('Inference-only operation; no learner binding')
    if (query.ndim != 4 or key.ndim != 4 or value.shape != key.shape
            or query.shape[:2] != (1, 32) or key.shape[:2] != (1, 16)
            or query.shape[2:] != key.shape[2:] or not 1 <= query.shape[2] <= 32768
            or any(x.dtype != query.dtype or x.device != query.device for x in (key, value))):
        raise ValueError('Complete unpadded 32Q/16KV self-attention operands required')
    if query.is_cuda and query.shape[2] > 1024:
        torch.cuda.empty_cache()
    states = torch.empty(1, query.shape[2], 32, query.shape[3],
                         device=query.device, dtype=query.dtype)
    for head in range(0, 32, 8):
        # Preserve the original represented head expansion and its order.
        repeated_k = key[:, head//2:(head+8)//2].repeat_interleave(2, dim=1)
        repeated_v = value[:, head//2:(head+8)//2].repeat_interleave(2, dim=1)
        for start in range(0, query.shape[2], CHUNK):
            end = min(start + CHUNK, query.shape[2])
            first, last = key_span(start, end)
            rows = torch.arange(start, end, device=query.device)[:, None]
            columns = torch.arange(first, last, device=query.device)[None, :]
            mask = ((columns <= rows) & (columns > rows - WINDOW))[None, None]
            part = torch.nn.functional.scaled_dot_product_attention(
                query[:, head:head+8, start:end], repeated_k[:, :, first:last],
                repeated_v[:, :, first:last], attn_mask=mask, scale=1.,
                dropout_p=0., is_causal=False)
            states[:, start:end, head:head+8] = part.transpose(1, 2)
    return states
