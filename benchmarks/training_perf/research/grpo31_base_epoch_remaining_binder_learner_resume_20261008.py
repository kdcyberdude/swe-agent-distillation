"""Source-staged original V5 learner with explicit earned six-epoch BASE provenance.

The unchanged native-value loss uses the original custom LoRA VJP. This module
does not qualify that derivative as native backward or the custom policy as the
actor. Default CLI use imports no framework; --run still needs the original
source/runtime/capacity/lease registry admission before any real CUDA update.
"""
import argparse
import hashlib
from pathlib import Path
import sys
from types import FunctionType

import grpo31_base_epoch_remaining_binder_handoff_resume_20261008 as handoff

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / 'grpo_workstation_lab/adapters/resum_grpo_training_native_value_v5.py'
SOURCE_SHA = 'adcedb51d2930769d14f9434f8ce8c9243f7cae26b08652c1041cd9f55e53c41'
KIND = 'grpo31_BASE_epoch_native_value_learner_resume_v1'
SOURCE_RECORD = HERE / 'grpo31-base-remaining-K6-learner-resume-20261008-source-candidate-v1.json'
ADMISSIONS = HERE / 'grpo31-base-remaining-K6-learner-resume-20261008-admissions-v1.json'


class RuntimeView:
    def __init__(self, namespace): self.namespace = namespace
    def __getattr__(self, name): return self.namespace[name]


def verify_native_values(path):
    global _NATIVE_VALUES
    if path is None: raise ValueError('Nonzero-variance BASE K6 update requires earned native CURRENT proof')
    proof = handoff.read(path)
    group_link = _PREPARATION['complete_group_binding']
    group = handoff.checked(group_link)
    handoff.checked(_PREPARATION['group_source_admission'])
    _NATIVE_VALUES, gate = handoff.verify_native_reuse(proof, _PREPARATION, group, old.file_sha256(Path(_GROUP['path'])))
    if (gate['actions'] != _GROUP['actions'] or group['policy_version'] != 'base'
        or proof['policy_checkpoint'] != group['checkpoint_id']):
        raise ValueError('Complete original BASE CURRENT/action coverage required')
    return proof


def prepared():
    if handoff.sha(SOURCE) != SOURCE_SHA: raise ValueError('Original V5 learner source changed')
    sys.path.insert(0, str(SOURCE.parent))
    import resum_grpo_training_native_value_v5 as source
    namespace = {key: value for key, value in source.__dict__.items() if not key.startswith('__')}
    namespace.update(__name__='_grpo31_BASE_epoch_native_learner', __file__=str(Path(__file__).resolve()))
    for key, value in source.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is source.__dict__:
            bound = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
            bound.__kwdefaults__ = value.__kwdefaults__; namespace[key] = bound
    namespace.update(handoff=handoff, SOURCE_RECORD=SOURCE_RECORD, ADMISSIONS=ADMISSIONS)
    namespace['_BASE_CONTRACT'] = {**source._BASE_CONTRACT, 'kind': KIND,
        'native_current_policy_witness': 'root_admitted_original_BASE_ACTING_CURRENT_per_attempt_closed_owner_epoch',
        'native_current_evidence_reuse': 'unchanged_represented_original_inputs_policy_raw_HTTP_and_earned_selected_action_CURRENT',
        'per_attempt_epoch_count': 6, 'per_attempt_epoch_binding_required': True,
        'SUMMARY_density_qualified': False, 'independent_full_policy_forward_qualified': False}
    namespace['CONTRACT'] = dict(namespace['_BASE_CONTRACT'])
    namespace['verify_native_values'] = FunctionType(verify_native_values.__code__, namespace,
        verify_native_values.__name__, verify_native_values.__defaults__, verify_native_values.__closure__)
    namespace['verify_native_values'].__kwdefaults__ = verify_native_values.__kwdefaults__
    original = namespace['_parent_admission']
    mapping = {'resum_grpo_training_native_value_admissions_v5': 'grpo31_BASE_epoch_native_value_admissions_v1',
        'resum_grpo_training_native_value_v5_source_review': 'grpo31_BASE_epoch_native_value_source_review_v1'}
    code = original.__code__.replace(co_consts=tuple(mapping.get(value, value) if isinstance(value, str) else value
        for value in original.__code__.co_consts))
    require_seams = [value for value in original.__code__.co_consts if isinstance(value, str) and value in mapping]
    if len(require_seams) != 2: raise ValueError('Exact original registry/review kind seams changed')
    bound = FunctionType(code, namespace, original.__name__, original.__defaults__, original.__closure__)
    bound.__kwdefaults__ = original.__kwdefaults__; namespace['_parent_admission'] = bound
    return namespace


def main():
    if '--run' not in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__); parser.parse_args()
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0,"optimizer_steps":0}'); return
    sys.argv.remove('--run')
    prepared()['main']()


if __name__ == '__main__': main()
