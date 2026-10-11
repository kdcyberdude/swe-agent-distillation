"""Original TRAIN K6 CPU handoff with canonical task8 metadata routes only."""
import hashlib
from pathlib import Path
from types import FunctionType

prior = __import__('grpo31_base_epoch_remaining_binder_TRAIN_handoff_resume_20261008')
stable = __import__('baseline32k-large-grpo-cycle-task8-stable_epoch-v2')
HERE = Path(__file__).resolve().parent


def prepared():
    namespace = dict(vars(prior), stable=stable, __file__=__file__,
        STABLE_SHA=hashlib.sha256(Path(stable.__file__).read_bytes()).hexdigest())
    for name, value in vars(prior).items():
        if isinstance(value, FunctionType) and value.__globals__ is vars(prior):
            function = FunctionType(value.__code__, namespace, value.__name__,
                value.__defaults__, value.__closure__)
            function.__kwdefaults__ = value.__kwdefaults__
            namespace[name] = function
    result = namespace['prepared']()
    result['task8_route_scope'] = dict(original_TRAIN_handoff=str(prior.__file__),
        original_body_and_density_arithmetic_unchanged=True,
        canonical_task8_stable_source=str(stable.__file__),
        optimizer_admission=False, numerical_qualification=False,
        pilot_training_quality_qualification=False, broader_quality_qualification=False)
    return result


if __name__ == '__main__':
    print('{"default_off":true,"source_only":true,"GPU_framework_calls":0}')
