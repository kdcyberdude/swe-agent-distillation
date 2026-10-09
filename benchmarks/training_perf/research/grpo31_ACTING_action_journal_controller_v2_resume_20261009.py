"""Fresh v2 service/source routes; original controller code unchanged."""
from pathlib import Path
from types import FunctionType
import grpo31_ACTING_action_journal_controller_resume_20261009 as old
import grpo31_ACTING_action_journal_service_v2_resume_20261009 as actor

namespace = dict(old.namespace, __file__=str(Path(__file__).resolve()), actor=actor, d=actor.d)
for name, value in old.namespace.items():
    if isinstance(value, FunctionType) and value.__globals__ is old.namespace:
        namespace[name] = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
globals().update({name:value for name,value in namespace.items() if not name.startswith('__')})
if __name__ == '__main__': main()
