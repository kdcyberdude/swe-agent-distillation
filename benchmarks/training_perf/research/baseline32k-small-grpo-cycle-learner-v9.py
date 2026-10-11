"""Original parent-owned task46 learner phase carrying exact prior skip state."""
import importlib.util
from pathlib import Path


if __name__ == '__main__':
    path = Path(__file__).with_name('baseline32k-small-grpo-cycle-entry-v9.py')
    spec = importlib.util.spec_from_file_location('_baseline_task46_phase',path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    entry.main()
