"""Route unchanged strict current AV PM readout to absolute-pin preparation v2."""
from pathlib import Path
import e2b_sft_AV_current_bandwidth_resume_20261008_readout as prior
import e2b_sft_AV_current_bandwidth_resume_20261008_controller_v2 as route

HERE = Path(__file__).resolve().parent


def prepared():
    prior.PREP, prior.ADMITTED = route.PREP, route.ADMITTED
    prior.CPU_PREP = HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-readout-preparation-v2.json'
    prior.CPU_ADMITTED = HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-readout-admitted-plan-v3.json'
    return prior.main


if __name__ == '__main__':
    prepared()()
