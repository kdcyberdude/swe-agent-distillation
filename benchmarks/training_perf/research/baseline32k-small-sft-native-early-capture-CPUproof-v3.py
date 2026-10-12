"""Same inherited public interfaces/stop guards exercised against new v3 routes."""
from types import FunctionType
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v3')
controller=__import__('baseline32k-small-sft-native-early-capture-controller-v3')
prior=__import__('baseline32k-small-sft-native-early-capture-CPUproof-v2')
checks=[]
def check(value,name):worker.require(value,name);checks.append(name)
inherited=worker.observer.private(prior.prior.prove,None,
    [("worker.PREFIX+name+'-v1.py'","worker.PREFIX+name+'-v3.py'",1)],
    globals_override=dict(worker=worker,controller=controller,check=check,checks=checks))
scope=dict(vars(prior),worker=worker,controller=controller,check=check,checks=checks,inherited=inherited)
prove=FunctionType(prior.prove.__code__,scope,'prove')

if __name__=='__main__':
    result=prove()
    check(worker.binding.Capture is worker.binding.prior.Capture,'Exact frozen Capture2 class; metadata retry adds no arithmetic/handler change')
    result.update(checks=len(checks),check_names=checks,
        correction='Metadata3 routes only; exact frozen Capture2 and native bodies, fresh AP3/PREP3/ENTRY3.')
    worker.write(worker.HERE/(worker.PREFIX+'CPUproof-v3.json'),result)
