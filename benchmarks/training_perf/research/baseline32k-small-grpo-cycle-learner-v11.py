"""Original parent-owned task46 learner, with exact per-row acting epochs."""
import importlib.util
from pathlib import Path


if __name__ == '__main__':
    path = Path(__file__).with_name('baseline32k-small-grpo-cycle-entry-v11.py')
    spec = importlib.util.spec_from_file_location('_baseline_task46_prefix04_phase', path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    entry.main()
