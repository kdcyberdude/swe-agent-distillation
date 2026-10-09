"""Original native-value learner with explicit TRAIN stable-epoch provenance."""
import argparse
from pathlib import Path
import sys
from types import FunctionType

import grpo31_base_epoch_remaining_binder_learner_resume_20261008 as prior
import grpo31_base_epoch_remaining_binder_TRAIN_handoff_resume_20261008 as handoff

PRIOR_SHA = 'a9474ed40cdf570317faab48c30e571eef30dccbd75d0d26c68eb9830fc14348'
HANDOFF_SHA = '8a174bb3865c04328bd1ba33b0b5c1e96f1df0e72690a7fd65bb4c0f64e658df'
HERE = Path(__file__).resolve().parent
KIND = 'grpo31_TRAIN_stable_epoch_native_value_learner_resume_v1'
SOURCE_RECORD = HERE / 'grpo31-base-remaining-independent-TRAIN-learner-resume-20261008-source-candidate-v1.json'
ADMISSIONS = HERE / 'grpo31-base-remaining-independent-TRAIN-learner-resume-20261008-admissions-v1.json'


def prepared():
    if prior.handoff.sha(prior.__file__) != PRIOR_SHA or prior.handoff.sha(handoff.__file__) != HANDOFF_SHA:
        raise ValueError('Frozen original BASE learner or explicit TRAIN handoff changed')
    namespace = prior.prepared()
    namespace.update(__name__='_grpo31_TRAIN_stable_epoch_native_learner', __file__=str(Path(__file__).resolve()),
        handoff=prior.RuntimeView(handoff.prepared()), SOURCE_RECORD=SOURCE_RECORD, ADMISSIONS=ADMISSIONS)
    contract = dict(namespace['_BASE_CONTRACT'])
    del contract['per_attempt_epoch_count']
    contract.update(kind=KIND, actual_policy_epoch_count_range=[1, 6],
        explicit_actual_epoch_to_attempt_mapping_required=True,
        native_current_policy_witness='root_admitted_independent_TRAIN_initial_BASE_earned_ACTING_CURRENT_actual_stable_or_multiple_owner_epochs',
        independently_prescribed_TRAIN_instance_id='rich_3882')
    namespace['_BASE_CONTRACT'] = contract; namespace['CONTRACT'] = dict(contract)
    original = namespace['_parent_admission']
    mapping = {'grpo31_BASE_epoch_native_value_admissions_v1': 'grpo31_TRAIN_stable_epoch_native_value_admissions_v1',
        'grpo31_BASE_epoch_native_value_source_review_v1': 'grpo31_TRAIN_stable_epoch_native_value_source_review_v1'}
    seams = [value for value in original.__code__.co_consts if isinstance(value, str) and value in mapping]
    if len(seams) != 2: raise ValueError('Exactly two explicit TRAIN admission/review kind seams required')
    code = original.__code__.replace(co_consts=tuple(mapping.get(value, value) if isinstance(value, str) else value for value in original.__code__.co_consts))
    function = FunctionType(code, namespace, original.__name__, original.__defaults__, original.__closure__)
    function.__kwdefaults__ = original.__kwdefaults__; namespace['_parent_admission'] = function
    return namespace


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print('{"status":"DEFAULT_OFF_SOURCE_ONLY","dispatch_ready":false,"GPU_calls":0,"framework_imports":0,"optimizer_steps":0}')


if __name__ == '__main__': main()
