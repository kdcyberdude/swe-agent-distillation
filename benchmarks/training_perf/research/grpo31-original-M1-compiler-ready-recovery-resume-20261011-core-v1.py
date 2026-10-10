"""Private compiler-visible namespace repair; native MLP arithmetic is unchanged."""
import hashlib
from pathlib import Path
import sys
from types import ModuleType

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
PRIOR=H/'grpo31-original-M1-runtime-next-resume-20261011-runtime-v1.py'
raw=PRIOR.read_bytes()
if len(raw)!=15062 or hashlib.sha256(raw).hexdigest()!='3aef4b82884a9a79496b3176f154d529a0a4aa64a557d2a06df486a3fe50743a':
    raise ValueError('Frozen original request/runtime provider')
prior=ModuleType('_private_M1_frozen_runtime');prior.__file__=str(PRIOR)
exec(compile(raw,str(PRIOR),'exec'),prior.__dict__)
original=prior.capture_core()._compiled_source
COMPILER_MODULE='_grpo31_original_M1_selected_compiler_forward_v1'

def compiler_namespace(original_forward,snapshot,state):
    require(COMPILER_MODULE not in sys.modules,'One fresh private compiler module; retain collisions')
    module=ModuleType(COMPILER_MODULE)
    module.__dict__.update(original_forward.__globals__)
    module.__name__=COMPILER_MODULE;module.__file__=original_forward.__code__.co_filename
    module.__package__=None;module.__loader__=None;module.__spec__=None
    module._m1_snapshot=snapshot
    # Strong ownership is installed before compilation; failures retain the module.
    state['compiler_module']=module;sys.modules[COMPILER_MODULE]=module
    return module.__dict__

before="    namespace = dict(original.__func__.__globals__, _m1_snapshot=snapshot)"
after="    namespace = compiler_namespace(original.__func__,snapshot,state)"
if original.count(before)!=1:raise ValueError('One copied native-global namespace seam')
compiled=original.replace(before,after)
before_bind="    mlp.forward = MethodType(namespace['forward'], mlp)"
after_bind=("    require(namespace['forward'].__globals__ is sys.modules[COMPILER_MODULE].__dict__\n"
            "            and namespace['forward'].__module__ == COMPILER_MODULE\n"
            "            and sys.modules[COMPILER_MODULE]._m1_snapshot is snapshot, 'Coherent retained compiler-visible private globals')\n"+before_bind)
if compiled.count(before_bind)!=1:raise ValueError('One selected native forward binding seam')
compiled=compiled.replace(before_bind,after_bind)
if compiled.replace(after_bind,before_bind).replace(after,before)!=original:
    raise ValueError('Whole native capture inverse except compiler namespace binding')
exec(compile(compiled,str(PRIOR)+':private_compiler_namespace_repair','exec'),globals())
_original_source=original;_compiled_source=compiled

if __name__=='__main__':print('DEFAULT_OFF: compiler namespace source only; original ACTING/root authority required')
