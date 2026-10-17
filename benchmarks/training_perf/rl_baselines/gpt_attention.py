"""Query tiling of the installed GPT-OSS eager inference attention, including sinks."""
import hashlib
import inspect
import ast
from pathlib import Path
from types import FunctionType

CHUNK = 32


def chunked(original, module, query, key, value, mask, **kwargs):
    import torch
    if query.shape[-2] <= CHUNK:
        if mask is not None:
            mask=mask.to(query.device)
        return original(module, query, key, value, mask, **kwargs)
    if torch.is_grad_enabled():
        raise ValueError('Only the original no-gradient eager inference branch is tiled')
    outputs = []
    for begin in range(0, query.shape[-2], CHUNK):
        end = min(begin+CHUNK, query.shape[-2])
        if mask is None or mask.shape[-2] == 1:
            part_mask = mask
        elif mask.shape[-2] == query.shape[-2]:
            part_mask = mask[..., begin:end, :]
        else:
            raise ValueError('Unexpected query mask geometry')
        if part_mask is not None:
            part_mask=part_mask.to(query.device)
        output, weights = original(module, query[..., begin:end, :], key, value, part_mask, **kwargs)
        if weights is not None:
            raise ValueError('Only the installed output-only eager implementation is supported')
        outputs.append(output)
    return torch.cat(outputs, dim=1), None


def install(model, audit):
    cells, visited = [], set()
    def visit(function):
        if not isinstance(function, FunctionType) or id(function) in visited:
            return
        visited.add(id(function))
        for name, cell in zip(function.__code__.co_freevars, function.__closure__ or (), strict=True):
            value = cell.cell_contents
            if name == 'eager_attention_forward':
                if value.__name__ != 'inplace_eager_attention_forward' or not value.__code__.co_filename.endswith('/temporary_patches/gpt_oss.py'):
                    raise ValueError('Installed GPT-OSS eager source differs from the qualified route')
                if all(id(cell) != id(previous[0]) for previous in cells):
                    cells.append((cell, value))
            else:
                visit(value)
        visit(getattr(function, '__wrapped__', None))
    for module in model.modules():
        if type(module).__name__ == 'GptOssAttention':
            visit(getattr(module.forward, '__func__', module.forward))
    if len(cells) != 1:
        raise ValueError('Expected one shared original eager closure, got '+str(len(cells)))
    status = dict(query_chunk=CHUNK, calls=0, restored=False,
                  original_source_sha256=hashlib.sha256(inspect.getsource(cells[0][1]).encode()).hexdigest(),
                  scope='Only no-gradient eager inference; original flex-attention learner unchanged')
    audit['gpt_oss_query_tiling'] = status
    for cell, original in cells:
        def routed(module, query, key, value, attention_mask, _original=original, **kwargs):
            status['calls'] += 1
            return chunked(_original, module, query, key, value, attention_mask, **kwargs)
        cell.cell_contents = routed
    def restore():
        for cell, original in cells:
            cell.cell_contents = original
        status['restored'] = True
    return restore


def installed_eager(torch):
    """Extract only the installed pure-Torch inference functions, with no patch/import side effects."""
    from typing import Optional
    container = Path('/env/venv/lib/python3.12/site-packages/unsloth_zoo/temporary_patches/gpt_oss.py')
    host = Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages/unsloth_zoo/temporary_patches/gpt_oss.py')
    path = container if container.exists() else host
    tree = ast.parse(path.read_text())
    parents = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
               and any(isinstance(child, ast.FunctionDef) and child.name=='inplace_eager_attention_forward'
                       for child in node.body)]
    if len(parents) != 1:
        raise ValueError('Installed eager source layout differs')
    names = {'repeat_kv', '_align_kv_to_mask', 'inplace_eager_attention_forward'}
    nodes = [child for child in parents[0].body if isinstance(child, ast.FunctionDef) and child.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError('Missing installed eager helper')
    scope = dict(torch=torch, nn=torch.nn, Optional=Optional, matmul=torch.matmul,
                 F_softmax=torch.nn.functional.softmax, F_dropout=torch.nn.functional.dropout)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope['inplace_eager_attention_forward']


def qualify(torch, device):
    """Represented BF16 operands versus FP64, declared forward relative-L2 limit.02."""
    from types import SimpleNamespace
    torch.manual_seed(9191)
    results = []
    eager = installed_eager(torch)
    with torch.no_grad():
        for name, queries, keys, window in [('causal', 128, 128, None), ('sliding', 128, 128, 32),
                                            ('cached_prefix', 96, 160, None)]:
            q = torch.randn(1, 64, queries, 64, dtype=torch.bfloat16, device=device)
            k = torch.randn(1, 8, keys, 64, dtype=torch.bfloat16, device=device)
            v = torch.randn_like(k)
            module = SimpleNamespace(sinks=torch.randn(64, dtype=torch.bfloat16, device=device),
                                     num_key_value_groups=8, training=False)
            positions = torch.arange(queries, device=device)[:, None] + keys-queries
            columns = torch.arange(keys, device=device)[None, :]
            valid = columns <= positions
            if window:
                valid &= columns > positions-window
            mask = torch.zeros(queries, keys, device=device).masked_fill(~valid, -torch.inf)[None, None]
            actual = chunked(eager, module, q.clone(), k, v, mask, scaling=.125)[0]
            kd = k.double().repeat_interleave(8, dim=1); vd = v.double().repeat_interleave(8, dim=1)
            logits = q.double() @ kd.transpose(-1, -2) * .125 + mask.double()
            sinks = module.sinks.double().view(1, 64, 1, 1).expand(1, 64, queries, 1)
            reference = (torch.softmax(torch.cat([logits, sinks], dim=-1), dim=-1)[..., :-1] @ vd).transpose(1, 2)
            relative = float((actual.double()-reference).norm()/reference.norm())
            native = eager(module, q.clone(), k, v, mask, scaling=.125)[0]
            native_relative = float((actual.float()-native.float()).norm()/native.float().norm())
            results.append(dict(name=name, finite=bool(torch.isfinite(actual).all()), relative_l2=relative,
                                native_relative_l2=native_relative,
                                relative_l2_limit=.02, passed=relative <= .02 and native_relative <= .02))
    if not all(r['passed'] and r['finite'] for r in results):
        raise ValueError('GPT-OSS query-tiling represented-input FP64 gate failed: '+str(results))
    return results
