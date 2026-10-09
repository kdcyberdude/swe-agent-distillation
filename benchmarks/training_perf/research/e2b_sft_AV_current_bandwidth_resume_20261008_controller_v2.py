"""Route the unchanged six-device PM controller to absolute-pin preparation v2."""
from pathlib import Path
import e2b_sft_AV_current_bandwidth_resume_20261008_controller as prior

HERE = Path(__file__).resolve().parent
PREP = HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-preparation-v2.json'
ADMITTED = HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-admitted-plan-v3.json'


def prepared():
    prior.PREP, prior.ADMITTED = PREP, ADMITTED
    prior.__file__ = str(Path(__file__).resolve())
    return prior.main


if __name__ == '__main__':
    prepared()()
