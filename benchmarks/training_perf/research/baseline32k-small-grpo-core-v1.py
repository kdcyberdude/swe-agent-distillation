"""Default-off baseline learner over the original actual-q GRPO objective.

Actor identity, fresh-group checks, original rewards/zero skips, clipping,
AdamW, export and restore remain in the frozen provider. Learner arithmetic
and saved-resume score identity are explicitly separate from the actor.
"""
from functools import partial
import hashlib
import importlib.util
from pathlib import Path
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'e2b_offpolicy_cycle_core_v2.py'
SOURCE_SHA = 'b223e89094ad864bd1b144fd5cc8e0d81dccd11dd0b95303fcf844ed00a08149'
LEARNER = HERE/'baseline32k-small-grpo-native-v1.py'


def load(path,name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create(*,enabled=False):
    if not enabled or hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('Explicit source-bound original actual-q baseline core required')
    original = load(SOURCE,'baseline_private_actual_q_core')
    learner = load(LEARNER,'baseline_private_resident_learner')
    original_private = original._basis._private
    helper = None
    bound = None

    def native():
        nonlocal helper
        if helper is None:
            import torch
            import e2b_grpo_native_v2 as factory
            helper = learner.create(torch,enabled=True)
            helper.BASE,helper.CONFIG_SHA256 = factory.BASE,factory.CONFIG_SHA256
        return helper

    def private():
        nonlocal bound
        value = original_private()
        value.native = native
        if bound is None:
            # Only serialization/restore resolve the new learner score tag.
            # Group/actor validators keep their original actor identity.
            for name in ('save_resume','restore_resume'):
                function = getattr(value,name)
                namespace = {**function.__globals__,'ARITHMETIC':learner.ARITHMETIC}
                replacement = FunctionType(function.__code__,namespace,function.__name__,
                    function.__defaults__,function.__closure__)
                replacement.__kwdefaults__ = function.__kwdefaults__
                setattr(value,name,replacement)
            bound = value
        elif value is not bound:
            raise ValueError('Original private learner namespace changed')
        return value

    original._basis._private = private
    names = ('validate_group','train_one_group','save_resume','restore_resume',
             'export_actor_adapter','full_cycle','validate_observed_density')
    return SimpleNamespace(native=native,
        **{name:partial(getattr(original,name),protocol=original.PROTOCOL) for name in names},
        expected_actor_shapes=original.expected_actor_shapes,PROTOCOL=original.PROTOCOL,
        ARITHMETIC=original.ARITHMETIC,LEARNER_ARITHMETIC=learner.ARITHMETIC,
        numerical_qualified=False,quality_qualified=False)


if __name__=='__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"genuine_updates":0}')
