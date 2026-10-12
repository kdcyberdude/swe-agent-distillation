"""Held source fix for saved-hook packing; v1 arithmetic and strict gates unchanged.

The missing lazy rounding helper must be pinned by any future preparation.
This file does not authorize a GPU retry just to repair source pins.
"""
import ast

import e2b_grpo_query_tile_capacity_resume_20261009_v1 as original


def run(plan_path, output):
    plan = original.read(plan_path)
    entry = str(original.Path(__file__).resolve())
    original.require(plan['worker'] == entry and plan['worker_sha256'] == original.sha(entry)
                     and plan['source_sha256'].get(entry) == original.sha(entry),
                     'Fresh v2 source admission required before entering the retained screen')
    raw = original.Path(original.__file__).read_text()
    original.require(original.sha(original.__file__) == '48581257d0ad6d598af0d3b502ffcc17744e42e87a647945059ab517cc65bc4f',
                     'Frozen v1 worker changed')
    node = next(node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    before = ast.get_source_segment(raw, node)
    old, new = '                return value\n', '                return value.detach()\n'
    original.require(before.count(old) == 1, 'Unique metadata saved-hook return seam required')
    after = before.replace(old, new)
    original.require(after.replace(new, old) == before, 'Full v1 run-source inverse differs')
    namespace = {**vars(original), '__file__': __file__}
    exec(compile(after, __file__ + ':same-v1-run-detached-saved-hook', 'exec'), namespace)
    return namespace['run'](plan_path, output)


if __name__ == '__main__':
    # Reuse the default-off CLI with the explicitly source-bound run replacement.
    original.run = run
    original.main()
