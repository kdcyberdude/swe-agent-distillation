"""Bounded actual private-source, registry and original warmup-order contracts."""
import inspect
import sys
import time
from pathlib import Path
from types import SimpleNamespace

worker=__import__('baseline32k-small-SFT-native-window-pilot-worker-v1')
controller=__import__('baseline32k-small-SFT-native-window-pilot-controller-v1')
checks=[]
def check(value,name):
    worker.require(value,name);checks.append(name)

def native_main():
    initial_adapter_sha256 = adapter_digest()
    return initial_adapter_sha256

class Registry:
    def __init__(self,original):self._local_mapping={};self.original=original
    def __getitem__(self,key):return self._local_mapping.get(key,self.original)
    def __setitem__(self,key,value):self._local_mapping[key]=value
    def __delitem__(self,key):del self._local_mapping[key]

def prove():
    began=time.monotonic();source=(worker.ROOT/'benchmarks/training_perf/sft.py').read_text()
    check(worker.run.sft600_source_inverse_verified and controller.main.sft600_source_inverse_verified,'Whole worker/controller inverse checks passed on actual source')
    check(worker.run.__globals__['guard'] is worker.guard and controller.main.__globals__['WORKER']==worker.ENTRY,'Actual private parent/child routes')
    check(all(getattr(worker.guard,name).__globals__['ENTRY']==worker.ENTRY and getattr(worker.guard,name).__globals__['AP']==worker.AP
        for name in ('rank_leases','queue_sources','review_sources')),'Actual inherited lease/source namespace reroutes')
    check("return self.text_model(input_ids=ids, use_cache=False).last_hidden_state" in source
        and 'hidden(ids)' in source and 'states = hidden(ids)' in source,'Native caller no padding/custom mask/cache/positions')
    check(source.index('initial_adapter_sha256 = adapter_digest()')<source.index('for repetition in range(args.repeats + 1):')
        and source.index('reset = not args.trajectory or repetition <= 1')<source.index('states = hidden(ids)'),
        'Original warmup precedes reset/Adam1, initial digest before any attention')
    check("--deterministic" not in inspect.getsource(worker.old.run)
        and "'--deterministic'" not in str(worker.EDITS) and worker.OPERATION['deterministic'] is False,
        'Full-model original deterministic=False preserved')
    check(len(worker.EDITS)==5 and '--profile' not in worker.EDITS[1][1]
        and 'No profiler' in worker.EDITS[-1][1],'Only profile removal, owned binding/digest/report edits')
    check(controller.main.__globals__['compare'] is controller.compare,'CPU compare inserted after original process wait/sampler stop')
    check(inspect.getsource(controller.old.main).index('sampler.close()')<inspect.getsource(controller.old.main).index('    passed = reason'),
        'Original trainer/telemetry stop before actual state reads')
    class Digest:
        value=None
        def initial(self,value):self.value=value
    digest=Digest();native=SimpleNamespace(main=native_main)
    native_main.__globals__['adapter_digest']=lambda:'represented-native-digest'
    worker.bind_native(native,digest)
    check(native.main()=='represented-native-digest' and digest.value=='represented-native-digest'
        and native.main.sft600_source_inverse_verified,'Actual main source seam calls initial digest exactly once')
    fake=SimpleNamespace(autograd=SimpleNamespace(Function=object,function=SimpleNamespace(once_differentiable=lambda value:value)))
    pilot=worker.binding.Pilot(fake,{'baseline':{'initial_adapter_sha256':['a']*6}},Path('/unused'),0)
    calls=[]
    def original(*args,**kwargs):calls.append('global');return 'native-global',None
    original.__module__='transformers.integrations.sdpa_attention'
    registry=Registry(original);gemma=SimpleNamespace(ALL_ATTENTION_FUNCTIONS=registry)
    pilot.attention=lambda *args:'native-window';pilot.capture=lambda *args:None
    module=SimpleNamespace(is_sliding=True,layer_idx=0,head_dim=256,sliding_window=512,is_causal=True)
    q=SimpleNamespace(shape=[1,8,32212,256]);mask=SimpleNamespace(shape=[1,1,32212,32212],requires_grad=False)
    with pilot.binding(gemma):
        check(registry['sdpa'](module,q,q,q,mask,scaling=1.0)==('native-window',None),'Actual local callback routes same original tensors')
        module.is_sliding=False
        check(registry['sdpa'](module,q,q,q,mask,scaling=1.0)==('native-global',None) and calls==['global'],'Global delegates original SDPA')
    check(registry['sdpa'] is original and registry._local_mapping=={},'Owned local registry deletion restores original mapping')
    for label in controller.POLICY['relative_L2_max']:
        check(controller.accept(label,True,0,0,0,0)['passed'],'Whole-zero native component preserved: '+label)
        check(not controller.accept(label,True,0,1,0,1)['passed'],'Whole-zero change rejected: '+label)
    check(controller.accept('raw_gradient',False,1,1,1,1)['passed'] is False,'Nonfinite diagnostics remain rejected/JSON-safe')
    check(worker.OPERATION['actual_tokens'][2]==32212 and 26*32212*256*2<512*2**20,'Actual full32K rank2 capture <=512MiB')
    check(not any(name in sys.modules for name in ('torch','transformers','safetensors','triton')),'Proof imports no framework/GPU/model')
    return dict(passed=True,checks=len(checks),check_names=checks,elapsed_seconds=time.monotonic()-began,
        actual_source_inverse_and_namespaces=True,framework_imports=0,GPU_calls=0,authority_calls=0,
        source_sha256={str(path):worker.sha(path) for path in [worker.ENTRY,Path(controller.__file__),Path(worker.binding.__file__),Path(__file__)]},
        scope='Actual stdlib source/namespace and registry callback contracts. No CUDA execution, tensor accuracy, actual mask payload, sustained MFU or training-quality qualification.')

if __name__=='__main__':worker.write(worker.HERE/'baseline32k-small-SFT-native-window-pilot-CPUproof-v1.json',prove())
