"""Exact six unstarted attempts; actual immutable owner-window budget."""
import ast
import inspect
import paired_internal_validation_continuation_entry_v1 as _continuation_entry_source
import paired_internal_validation_continuation_common_v2 as v
globals().update({name: value for name, value in vars(_continuation_entry_source).items() if not name.startswith('__') and name != 'v'})
_tree = ast.parse(inspect.getsource(_continuation_entry_source.main)); _changes = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Attribute) and ast.unparse(node) == 'v.TIMEOUT':
        replacement = ast.parse("manifest['resource_request']['timeout_seconds']", mode='eval').body
        node.__class__ = replacement.__class__; node.__dict__.clear(); node.__dict__.update(replacement.__dict__); _changes += 1
assert _changes == 1
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
if __name__ == '__main__': main()
