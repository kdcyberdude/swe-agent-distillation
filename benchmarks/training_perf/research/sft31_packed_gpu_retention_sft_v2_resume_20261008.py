"""Append-only launcher metadata routes; frozen selected full-update body."""
from pathlib import Path

import sft31_packed_gpu_retention_sft_resume_20261008 as prior

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = 'c1d10f3f5325701669bcd27f6bd905f6baf6e45791cf28f3644b6d46113d99b1'


def prepared():
    prior.require(prior.sha(SOURCE) == SOURCE_SHA, 'Original full selected SFT wrapper changed')
    prior.PREP = prior.HERE / 'sft31-packed-gpu-retention-resume-20261008-preparation-v2.json'
    prior.ADMITTED = prior.HERE / 'sft31-packed-gpu-retention-resume-20261008-admitted-plan-v3.json'
    prior.__file__ = str(Path(__file__).resolve())
    return prior


if __name__ == '__main__':
    prepared().main()
