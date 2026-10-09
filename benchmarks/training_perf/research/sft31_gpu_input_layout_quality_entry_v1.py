"""Six-changing-update quality milestone reusing the frozen layout-entry lifecycle."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

RESEARCH = Path(__file__).resolve().parent
BASE = RESEARCH / 'sft31_gpu_input_layout_sft_entry_v1.py'
BASE_SHA = '982dfb3aa410fcf40e53fab83b5f4c51f97008800554557be74a9e724128c3c5'
PLAN = RESEARCH / 'sft31-gpu-input-layout-quality-v1-plan.json'
HOLDOUT = RESEARCH / 'sft-quality-preparation-v1/sft_quality_holdout44_v1.json'
HOLDOUT_SHA = '0a1e3ca8ed0cf056c3a24fa1baeef7e36025ffb4c15977f548f969da6a47cd49'


def namespace():
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != BASE_SHA:
        raise ValueError('Frozen shared native/SFT/layout lifecycle changed')
    spec = importlib.util.spec_from_file_location('_sft31_quality_layout_lifecycle_v1', BASE)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    original_argv, original_preflight = base.sft_argv, base.preflight

    def sft_argv(output):
        argv = original_argv(output)
        argv[argv.index('--repeats') + 1] = '6'
        return argv + ['--export-adapters', '--quality-inputs', str(HOLDOUT),
                       '--quality-inputs-sha256', HOLDOUT_SHA]

    def preflight():
        plan = original_preflight()
        base.require(plan['milestone_schema'] == 'sft31_gpu_input_layout_quality_milestone_v1'
            and plan['quality']['margin_nats_per_token'] == .01
            and plan['source_sha256'][str(Path(__file__).resolve())] == base.sha(__file__),
            'New quality milestone/outer entry source identity required')
        base.require(sys.argv[sys.argv.index('--layout') + 1] == 'gpu',
            'Only the selected candidate milestone is admitted; no automatic fresh control')
        output = Path(sys.argv[sys.argv.index('--output') + 1])
        output.mkdir(parents=True, exist_ok=True)
        base.write(output / ('gpu-layout-quality-wrapper-rank' + os.environ['LOCAL_RANK'] + '.json'),
            {'schema': 'sft31_gpu_input_layout_quality_wrapper_v1', 'rank': int(os.environ['LOCAL_RANK']),
             'outer_entry_sha256': base.sha(__file__), 'shared_entry_sha256': BASE_SHA,
             'plan_sha256': base.sha(PLAN), 'actual_original_SFT_argv': sft_argv(output),
             'shared_lifecycle_and_native_math_unchanged': True, 'quality_reference': plan['reference']['job'],
             'scope': plan['measurement_scope']})
        return plan

    # Only these two configuration bindings and the preflight witness change.
    # Native execution, original SFT main, callbacks/cache cleanup remain shared.
    base.PLAN = PLAN
    base.sft_argv = sft_argv
    base.preflight = preflight
    return base


if __name__ == '__main__':
    namespace().main()
