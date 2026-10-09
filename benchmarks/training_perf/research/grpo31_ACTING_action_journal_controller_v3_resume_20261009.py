"""Fresh journal retry routes; original controller behavior unchanged."""
from pathlib import Path
from types import FunctionType
import grpo31_ACTING_action_journal_controller_resume_20261009 as old
import grpo31_ACTING_action_journal_service_v3_resume_20261009 as actor

namespace = dict(old.namespace, __file__=str(Path(__file__).resolve()), actor=actor, d=actor.d)
for name, value in old.namespace.items():
    if isinstance(value, FunctionType) and value.__globals__ is old.namespace:
        routes = {'-admitted-plan-v2.json':'-admitted-plan-v3.json',
            '-GPU-preparation-v2.json':'-GPU-preparation-v3.json',
            '-held-service-template-v2.json':'-held-service-template-v3.json'}
        constants = tuple(routes.get(item,item) if isinstance(item,str) else item for item in value.__code__.co_consts)
        namespace[name] = FunctionType(value.__code__.replace(co_consts=constants), namespace, value.__name__, value.__defaults__, value.__closure__)
globals().update({name:value for name,value in namespace.items() if not name.startswith('__')})
if __name__ == '__main__': main()
