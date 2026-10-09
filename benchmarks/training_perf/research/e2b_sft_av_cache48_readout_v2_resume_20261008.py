"""Corrected prospective metadata and explicit matched-argv guard for cache48."""
import hashlib
import inspect
from pathlib import Path

import e2b_sft_av_cache48_readout_resume_20261008 as prior
import e2b_sft_av_cache48_v2_resume_20261008 as worker

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = '6ba96f69816f99609a8420732df0cd61ed6bcb1bb2db6952baa30d840a7e4db5'


def prepared():
    prior.require(hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA,
                  'Original 48-update reader changed')
    prior.PREP = prior.HERE / 'e2b-sft-av-cache48-readout-resume-20261008-preparation-v2.json'
    prior.ADMITTED = prior.HERE / 'e2b-sft-av-cache48-readout-resume-20261008-admitted-plan-v3.json'
    prior.__file__ = str(Path(__file__).resolve())
    worker.fork_source = worker.prior.fork_source
    prior.worker = worker
    source = inspect.getsource(prior.analyze)
    before = '    joint.compare_identity(a, b)\n'
    after = before + "    require(joint.training_argv(plans['native']['sft_arguments']) == joint.training_argv(plans['av']['sft_arguments']), 'Matched native/candidate original training argv')\n"
    prior.require(source.count(before) == 1 and after not in source, 'Exact matched-argv admission seam')
    changed = source.replace(before, after, 1)
    prior.require(changed.replace(after, before, 1) == source, 'Original numerical/state reader unchanged')
    namespace = dict(vars(prior))
    exec(compile(changed, __file__ + ':explicit-matched-training-argv', 'exec'), namespace)
    prior.analyze = namespace['analyze']
    return prior


if __name__ == '__main__':
    prepared().main()
