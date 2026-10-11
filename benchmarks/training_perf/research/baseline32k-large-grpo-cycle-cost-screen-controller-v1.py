"""Original learner4 controller, bounded for the first-segment diagnostic."""
import importlib.util
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
WORKER = HERE / 'baseline32k-large-grpo-cycle-cost-screen-worker-v1.py'
spec = importlib.util.spec_from_file_location('original_learner4_controller', HERE / 'baseline32k-large-grpo-cycle-controller-v4.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
replacements = {
    3300: 850,
    'learner-audit-update-export-reload': 'canonical-first-segment-cost-diagnostic',
    'All six exclusively leased cards across real learner audit/update/export/reload. Passive counter startup and interval-edge bytes remain unknown.':
        'All six exclusively leased cards across canonical first-segment diagnostic. Passive counter startup and interval-edge bytes remain unknown.',
    'Original complete-K6 learner stage did not close on all six ranks':
        'Canonical first-segment diagnostic did not close on all six ranks',
}
constants = original.main.__code__.co_consts
for value in replacements:
    if constants.count(value) != 1:
        raise ValueError('Exact original controller duration/phase/receipt seam')
summary_names = {'learner_stage_completed': 'diagnostic_stage_completed',
                 'learner_optimizer_steps': 'optimizer_steps'}
summary_tuple = next(value for value in constants if isinstance(value, tuple)
                     and 'learner_stage_completed' in value)
assert all(summary_tuple.count(key) == 1 for key in summary_names)
code = original.main.__code__.replace(co_consts=tuple(
    tuple(summary_names.get(item, item) for item in value) if value is summary_tuple else
    replacements.get(value, value) if isinstance(value, (str, int)) else value
    for value in constants))
main = FunctionType(code, dict(vars(original), WORKER=WORKER), original.main.__name__)

if __name__ == '__main__':
    main()
