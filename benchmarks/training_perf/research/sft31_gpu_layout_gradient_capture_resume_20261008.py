"""Default-off resume of the admitted original batch0 capture; no math change."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTRY = HERE / 'sft31_gpu_layout_gradient_capture_entry_v1.py'
PLAN = HERE / 'sft31-resume-20261008-gradient-capture-plan.json'


if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('_sft31_original_gradient_capture_entry', ENTRY)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    entry.PLAN = PLAN
    entry.main()
