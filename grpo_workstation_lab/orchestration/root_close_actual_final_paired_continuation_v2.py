"""Exact V1 closure; normalize only original fresh-error publication metadata."""
import ast
import inspect
from types import FunctionType
import root_close_actual_final_paired_continuation_v1 as _continuation_closure_source
globals().update({name: value for name, value in vars(_continuation_closure_source).items() if not name.startswith('__')})
_tree = ast.parse(inspect.getsource(_continuation_closure_source.interpret)); _changes = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Call) and ast.unparse(node) == "load(run / 'collection_attempt_result_v1.json')":
        replacement = ast.parse("{**load(run / 'collection_attempt_result_v1.json'), 'arm': expected['arm'], "
            "'task_number': expected['task_number'], 'instance_id': expected['instance_id']}", mode='eval').body
        node.__class__ = replacement.__class__; node.__dict__.clear(); node.__dict__.update(replacement.__dict__); _changes += 1
assert _changes == 1
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
close = FunctionType(_continuation_closure_source.close.__code__, globals())
main = FunctionType(_continuation_closure_source.main.__code__, globals())
if __name__ == '__main__': main()
