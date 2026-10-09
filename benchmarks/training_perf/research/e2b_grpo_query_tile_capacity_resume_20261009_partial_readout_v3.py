"""Specific C1 partial reader with both retained arms loaded before classification."""
import ast

import e2b_grpo_query_tile_capacity_resume_20261009_partial_readout_v2 as original

BEFORE = "            metric = full_metric(ref, arrays[arm])\n"
AFTER = "        for arm in ('current_native', 'candidate'):\n            metric = full_metric(ref, arrays[arm])\n"


def source():
    raw = original.Path(original.__file__).read_text()
    original.require(original.sha(original.__file__) == '2cfc5993050f840439dfba2a00f3b9f82d767ca3b6ea154b80379c909abeff25',
                     'Frozen partial v2 reader changed')
    node = next(node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    before = ast.get_source_segment(raw, node)
    original.require(before.count(BEFORE) == 1, 'Unique array-load/classification split seam required')
    after = before.replace(BEFORE, AFTER)
    original.require(after.replace(AFTER, BEFORE) == before, 'Full partial v2 source inverse differs')
    return before, after


def run(plan_path, output):
    plan = original.read(plan_path)
    entry = str(original.Path(__file__).resolve())
    original.require(plan['reader'] == entry and plan['reader_sha256'] == original.sha(entry)
                     and plan['source_sha256'].get(entry) == original.sha(entry), 'Fresh partial v3 root CPU source admission required')
    namespace = {**vars(original), '__file__': __file__}
    exec(compile(source()[1], __file__ + ':both-arms-loaded-before-classification', 'exec'), namespace)
    return namespace['run'](plan_path, output)


if __name__ == '__main__':
    original.run = run
    original.main()
