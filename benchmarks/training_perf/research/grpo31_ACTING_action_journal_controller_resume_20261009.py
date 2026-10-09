"""Fresh bounded matched control/candidate; original owner/lease/cleanup guards."""
from pathlib import Path
from types import FunctionType
import grpo31_ACTING_observer_profile_controller_resume_20261009 as prior
import grpo31_ACTING_action_journal_service_resume_20261009 as actor

namespace = dict(prior.__dict__, __file__=str(Path(__file__).resolve()), actor=actor, d=actor.d,
    PREFIX='grpo31-ACTING-action-journal-')
for name, function in prior.__dict__.items():
    if isinstance(function, FunctionType) and function.__globals__ is prior.__dict__:
        clone = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
        clone.__kwdefaults__ = function.__kwdefaults__; namespace[name] = clone
globals().update({name:value for name,value in namespace.items() if not name.startswith('__')})

if __name__ == '__main__': main()
