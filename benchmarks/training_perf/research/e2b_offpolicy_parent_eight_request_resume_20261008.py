"""Session lifecycle with the prospective eight-step public collection budget.

Original actor sampling/model arithmetic, collector, learner and resource guards
remain frozen. Only the private public collector step cap changes from2to8.
"""
import copy
from pathlib import Path

from e2b_offpolicy_admission_v1 import require, sha
from e2b_reboot_committed_admission_resume_20261008 import install
from e2b_eight_step_collector_v2_resume_20261008 import BUDGET, collector_run
from e2b_chat_capture_eight_request_resume_20261008 import binding

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'e2b_offpolicy_parent_session_resume_20261008.py'
SOURCE_SHA = 'c775134a4415bb35286a71db0582a591e0878e25ac687b7d9060f8703022f5d5'
OBSERVER = 'e2b_reboot_committed_sampler_resume_20261008.CommittedCycleWitness'
OLD_OBSERVER = 'e2b_cycle_runtime_witness_v1.CycleWitness'
LEARNER = HERE / 'e2b_reboot_committed_learner_resume_20261008.py'
VERSION = 'e2b_prospective_offpolicy_parent_eight_request_resume_20261008'


def normalize_observer(packet):
    normalized = copy.deepcopy(packet)
    overrides = normalized['actor_overrides']
    require(overrides.count('--worker-extension-cls') == 1, 'Unique actor observer option required')
    index = overrides.index('--worker-extension-cls') + 1
    require(overrides[index] == OBSERVER, 'Explicit committed sampler observer required')
    overrides[index] = OLD_OBSERVER
    return normalized


def prepared():
    require(sha(SOURCE) == SOURCE_SHA, 'Frozen session lifecycle changed')
    install()
    code = SOURCE.read_text()
    before = "VERSION = 'e2b_prospective_offpolicy_parent_session_resume_20261008'"
    require(code.count(before) == 1, 'Unique session entry version seam changed')
    namespace = {'__name__': '_e2b_committed_session_lifecycle', '__file__': str(Path(__file__).resolve())}
    exec(compile(code.replace(before, 'VERSION = ' + repr(VERSION)),
                 str(SOURCE) + ':committed-observer-entry', 'exec'), namespace)
    runtime = namespace['prepared']()
    original_admission = runtime.admission
    def admission(packet):
        require(packet['rollout_budget'] == BUDGET, 'Prospective eight-step collection budget required')
        require(packet['chat_capture_policy'] == binding() and packet['source_sha256'].get(binding()['module']) == binding()['module_sha256'], 'Prospective private eight-request capture source required')
        require(packet['source_sha256'].get(str(HERE / 'e2b_eight_step_collector_v2_resume_20261008.py')) == sha(HERE / 'e2b_eight_step_collector_v2_resume_20261008.py'), 'Pinned private step-budget collector required')
        paths = (Path(__file__).resolve(), SOURCE, LEARNER,
                 HERE / 'e2b_reboot_committed_admission_resume_20261008.py',
                 HERE / 'e2b_reboot_committed_sampler_resume_20261008.py',
                 HERE / 'e2b_reboot_committed_cpu_proof_resume_20261008.py')
        require(all(packet['source_sha256'].get(str(path)) == sha(path) for path in paths),
                'Complete private committed-observer/admission/learner proof pins required')
        # The original mathematical qualification compares the unchanged recipe
        # after only the observer class is normalized. Actual launch retains the
        # new class and independently pins its source; no qualification is refit.
        report = original_admission(normalize_observer(packet))
        return {**report, 'committed_sampler_observer': OBSERVER,
                'observer_only_recipe_normalization': OLD_OBSERVER,
                'graphics_epoch_rebinding': packet['graphics_epoch_rebinding'],
                'original_density_status': 'FAILED_UNCHANGED'}
    runtime.admission = runtime.main.__globals__['admission'] = admission
    runtime.main.__globals__['LEARNER'] = LEARNER
    runtime.main.__globals__['_offpolicy_collect'] = collector_run
    return runtime


if __name__ == '__main__':
    import json
    import sys
    from contextlib import redirect_stdout
    if sys.argv[1:] == ['--cpu-preflight']:
        from e2b_offpolicy_parent_v4 import cpu_preflight
        with redirect_stdout(sys.stderr):
            report = cpu_preflight(json.load(sys.stdin))
        print(json.dumps(report))
    else:
        prepared().main()
