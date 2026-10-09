"""Default-off original batch0 capture with the v2 bounded clone ledger."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTRY = HERE / 'sft31_gpu_layout_gradient_capture_entry_v1.py'
PLAN = HERE / 'sft31-resume-20261008-gradient-capture-plan-v2.json'
OBSERVER = HERE / 'sft31_gpu_layout_gradient_observer_v2_resume_20261008.py'


if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('_sft31_original_gradient_capture_entry_v2', ENTRY)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    entry.PLAN, entry.OBSERVER = PLAN, OBSERVER
    entry.main()
