"""Correct the retained suffix intent path scope; preserve v1 and its failure."""
import inspect
from pathlib import Path

import e2b_TRAIN29_prompt_tail_combined_reader_resume_20261009_v1 as old


BEFORE = "Path(c['intent']).parent == directory/'containers0' and Path(c['intent']).exists()"
AFTER = "Path(c['intent']).parent in {directory/f'containers{i}' for i in expected_indices} and Path(c['intent']).is_file()"
source = inspect.getsource(old.assess)
changed = old.guard.substitute(source, [(BEFORE, AFTER)])
old.require(changed.replace(AFTER, BEFORE, 1) == source, 'Entire reader inverse except exact suffix intent scope')
namespace = {**vars(old), '__file__': __file__}
exec(compile(changed, __file__ + ':actual-suffix-intents', 'exec'), namespace)
original_assess = namespace['assess']


def assess(plan):
    job, *_ = old.exact_operation(plan)
    directory = job/'worker/cycle'
    parent = old.read(directory/'full-cycle-parent.json')
    expected = {p for i in range(1, 6) for p in (directory/f'containers{i}').glob('*.intent.json')}
    old.require(len(expected) == 10 and all(p.is_file() for p in expected)
                and {Path(c['intent']) for c in parent['owned_container_closures']} == expected,
                'Exact original ten suffix tool/grader intents and closure set required')
    result = original_assess(plan)
    result['reader_revision'] = 2
    result['retained_failure_v1'] = str(old.HERE/'e2b_TRAIN29_prompt_tail_combined_reader_result_resume_20261009_v1.json')
    result['intent_scope_correction'] = 'Original suffix attempts1–5 use containers1–5; attempt0 containers0 belongs to its separate earned epoch. Every actual intent remains present and closed.'
    return result


namespace.update(assess=assess, PREPARATION=old.HERE/'e2b_TRAIN29_prompt_tail_combined_reader_preparation_resume_20261009_v2.json')
main_source = inspect.getsource(old.main)
main_source = old.guard.substitute(main_source, [("sorted(os.sched_getaffinity(0)) == [45]", "sorted(os.sched_getaffinity(0)) == [43]")])
exec(compile(main_source, __file__ + ':disjoint-root-CPU43', 'exec'), namespace)


if __name__ == '__main__':
    namespace['main']()
