"""Original parent-owned task49 learner phase carrying exact prior skip state."""
import importlib.util
from pathlib import Path


if __name__ == '__main__':
    path = Path(__file__).with_name('baseline32k-small-grpo-cycle-entry-v13.py')
    spec = importlib.util.spec_from_file_location('_baseline_task49_phase',path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    entry.main()
