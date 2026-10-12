"""Actual inherited CPU capture/stop checks plus positive and negative NVMe routing cases."""
import argparse
import inspect
import json
from pathlib import Path
from types import FunctionType
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v4')
controller=__import__('baseline32k-small-sft-native-early-capture-controller-v4')
root=__import__('baseline32k-small-sft-native-early-capture-root-v4')
prior=__import__('baseline32k-small-sft-native-early-capture-CPUproof-v2')
checks=[]
def check(value,name):worker.require(value,name);checks.append(name)
inherited=worker.observer.private(prior.prior.prove,None,
    [("worker.PREFIX+name+'-v1.py'","worker.PREFIX+name+'-v4.py'",1)],
    globals_override=dict(worker=worker,controller=controller,check=check,checks=checks))
scope=dict(vars(prior),worker=worker,controller=controller,check=check,checks=checks,inherited=inherited)
prove_inherited=FunctionType(prior.prove.__code__,scope,'prove')

def prove():
    result=prove_inherited()
    check(worker.binding.Capture is worker.prior.binding.Capture,'Exact frozen v3 Capture class')
    check(worker.OPERATION is worker.prior.OPERATION and worker.EDITS is worker.prior.EDITS
        and worker.NATIVE_EDITS is worker.prior.NATIVE_EDITS,'Original operation/native arithmetic objects unchanged')
    plan=dict(job_label='baseline32k-small-SFT-native-early-capture-v4',
        output_routing=dict(queue=str(worker.OUTPUT_QUEUE),filesystem=str(worker.OUTPUT_BASE)))
    expected=worker.OUTPUT_QUEUE/'jobs'/plan['job_label']/'worker'
    check(controller.output_route(plan,expected)==expected,'Actual controller accepts exact pinned NVMe output')
    check(root.output_filesystem(worker,plan)==worker.OUTPUT_BASE,'Actual root measures the existing NVMe output filesystem')
    for output in (worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/plan['job_label']/'worker',
        worker.OUTPUT_QUEUE/'jobs'/'wrong-label'/'worker',Path('relative-worker')):
        try:controller.output_route(plan,output)
        except ValueError:check(True,'Actual controller rejects alternate output: '+str(output))
        else:raise AssertionError('Alternate output accepted')
    check(root.admit.sft600_source_inverse_verified and root.admit.__globals__['worker'] is worker
        and root.admit.__globals__['__file__']==str(Path(root.__file__).resolve()),'Actual root inverse/new worker/source identity')
    root_source=inspect.getsource(root.prior.admit)
    for old,new,count in root.EDITS:root_source=root_source.replace(old,new)
    check('shutil.disk_usage(output_filesystem(w,prep)).free' in root_source
        and "free >= prep['cost']['owned_output_max_bytes'] + prep['cost']['disk_headroom_bytes']" in root_source,
        'Same8GiB+544MiB threshold measures actual output filesystem')
    retained=worker.read(worker.HERE/(worker.PREFIX+'PREP-v3.json'))
    check(retained['cost']['owned_output_max_bytes']==544*2**20
        and retained['cost']['disk_headroom_bytes']==8*2**30
        and [retained['cost'][key] for key in ('worker_seconds','controller_seconds','queue_seconds')]==[100,110,120],
        'Frozen byte reserves and100/110/120-second bounds')
    old_queue=worker.QUEUE_PREDECESSOR_SOURCE.read_text();new_queue=worker.QUEUE_SOURCE.read_text()
    old='(("cpu_threads", 32), ("timeout_seconds", 3600))'
    new='(("cpu_threads", 32), ("timeout_seconds", 7200))'
    check(worker.sha(worker.QUEUE_PREDECESSOR_SOURCE)==worker.QUEUE_PREDECESSOR_SHA256
        and worker.sha(worker.QUEUE_SOURCE)==worker.QUEUE_SOURCE_SHA256
        and old_queue.count(old)==1 and new_queue.count(new)==1
        and old_queue.replace(old,new)==new_queue and new_queue.replace(new,old)==old_queue,
        'Exact retained/current queue source inverse; only general lifetime ceiling changed')
    paths=[worker.HERE/(worker.PREFIX+name+'-v4.py')
        for name in ('binding','worker','controller','root','PREP-build','CPUproof')]
    result.update(checks=len(checks),check_names=checks,
        source_sha256={str(path):worker.sha(path) for path in paths},
        correction='Only fresh NVMe queue/output routing; inherited all-six source/lease/allocator/math/stop/bounds unchanged.',
        prepared_queue=str(worker.OUTPUT_QUEUE),actual_NVMe_dispatch_qualified=False)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true')
    result=prove()
    if parser.parse_args().check:print(json.dumps(result))
    else:worker.write(worker.HERE/(worker.PREFIX+'CPUproof-v4.json'),result)
