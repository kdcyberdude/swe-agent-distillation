"""Bind the frozen strict32k witness to the separate matched-cast actor93."""
from types import FunctionType

import qatservicev92_witness as frozen
import actor93_eager_diagnostic_launcher_v2 as launcher

CGROUP = frozen.CGROUP.replace(frozen.launcher.UNIT, launcher.UNIT)
stable = frozen.stable
resident = frozen.resident
_scope = {**frozen.__dict__, 'launcher': launcher, 'CGROUP': CGROUP}


class ServiceWitness(frozen.ServiceWitness):
    # Retain the original __class__ closure: self is also a frozen witness, so
    # its zero-argument super still reaches the unchanged process witness.
    __init__ = FunctionType(frozen.ServiceWitness.__init__.__code__, _scope,
        '__init__', frozen.ServiceWitness.__init__.__defaults__,
        frozen.ServiceWitness.__init__.__closure__)
    __call__ = FunctionType(frozen.ServiceWitness.__call__.__code__, _scope,
        '__call__', frozen.ServiceWitness.__call__.__defaults__,
        frozen.ServiceWitness.__call__.__closure__)
