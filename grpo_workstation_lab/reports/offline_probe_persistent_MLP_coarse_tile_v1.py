"""One BM64/BN128 explicit-target CPU compiler probe; original kernel unchanged."""
import ast
import inspect
import offline_compile_persistent_MLP_input_vjp_v1 as original

tree = ast.parse(inspect.getsource(original.main))
changes = 0
for node in ast.walk(tree):
    if isinstance(node, ast.Dict):
        keys = [key.value if isinstance(key, ast.Constant) else None for key in node.keys]
        if keys == ['M', 'N', 'K', 'BM', 'BN', 'BK', 'POLL_LIMIT']:
            assert node.values[3].value == 32 and node.values[4].value == 64
            node.values[3].value, node.values[4].value = 64, 128
            changes += 1
        if 'rows' in keys:
            rows = node.values[keys.index('rows')]
            assert isinstance(rows, ast.List) and [item.value for item in rows.elts] == [1, 1024, 575]
            rows.elts = [ast.Constant(1024)]
            changes += 1
assert changes == 2
scope = {**original.__dict__, '__file__': __file__}
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), scope)
if __name__ == '__main__': scope['main']()
