"""Read closed native kernel sources and bind their actual autotune cache keys."""
import ast
import hashlib
import json
from pathlib import Path

from torch._inductor.runtime.autotune_cache import AutotuneCache

result = {}
for label in ('original', 'lanes12'):
    root = Path('/'+label)
    configs = {str(p.relative_to(root)): dict(value=json.loads(p.read_text()),
        sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in root.rglob('*.best_config')}
    programs, skipped = [], []
    for path in root.rglob('*.py'):
        source = path.read_text()
        if '@triton.jit' not in source:
            continue
        tree = ast.parse(source)
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
            any(ast.unparse(d).startswith('triton.jit') for d in n.decorator_list)]
        if len(functions) != 1:
            skipped.append(dict(path=str(path.relative_to(root)), top_level_JIT_functions=len(functions)))
            continue
        function = functions[0]
        decorators = [ast.unparse(d) for d in function.decorator_list]
        function.name = 'content_kernel'
        function.decorator_list = []
        semantic = ast.dump(function, include_attributes=False)
        cache = Path(AutotuneCache._make_local_cache_key(str(path.parent), AutotuneCache._prepare_key(str(path))))
        relative = str(cache.relative_to(root))
        programs.append(dict(path=str(path.relative_to(root)), source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            function_AST=semantic, function_AST_sha256=hashlib.sha256(semantic.encode()).hexdigest(),
            decorators=decorators, cache_key=relative, cache_key_exists=relative in configs,
            source=source))
    result[label] = dict(configs=configs, programs=programs, skipped=skipped)
print(json.dumps(result))
