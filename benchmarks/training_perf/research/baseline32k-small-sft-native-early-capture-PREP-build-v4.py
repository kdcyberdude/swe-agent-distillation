"""Retain v3 sources/workload/resources and add only fresh NVMe output routes."""
import argparse
import copy
from pathlib import Path
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v4')

def build():
    predecessor=worker.HERE/(worker.PREFIX+'PREP-v3.json')
    worker.require(worker.sha(predecessor)==worker.PREDECESSOR_SHA256,'Exact retained v3 packet')
    plan=copy.deepcopy(worker.read(predecessor))
    proof_path=worker.HERE/(worker.PREFIX+'CPUproof-v4.json');proof=worker.read(proof_path)
    worker.require(proof['passed'] and proof['framework_imports']==proof['GPU_calls']==
        proof['authority_calls']==proof['tensor_payload_reads']==0,'Actual bounded CPU routing proof')
    plan.update(schema='baseline32k_small_SFT_native_early_capture_PREP_v4',
        job_label='baseline32k-small-SFT-native-early-capture-v4',
        output_routing=dict(queue=str(worker.OUTPUT_QUEUE),filesystem=str(worker.OUTPUT_BASE)))
    worker.require(plan['source_sha256'][str(worker.QUEUE_SOURCE)]==worker.QUEUE_PREDECESSOR_SHA256,
        'Retained predecessor queue source contract')
    worker.require(worker.sha(worker.QUEUE_SOURCE)==worker.QUEUE_SOURCE_SHA256
        and worker.sha(worker.QUEUE_PREDECESSOR_SOURCE)==worker.QUEUE_PREDECESSOR_SHA256,
        'Exact current queue and retained old source')
    plan['source_sha256'][str(worker.QUEUE_SOURCE)]=worker.QUEUE_SOURCE_SHA256
    plan['queue_source_rebind']=dict(path=str(worker.QUEUE_SOURCE),prior_sha256=worker.QUEUE_PREDECESSOR_SHA256,
        current_sha256=worker.QUEUE_SOURCE_SHA256,retained_source=str(worker.QUEUE_PREDECESSOR_SOURCE),
        exact_change='General queue timeout ceiling3600->7200; capture120s unchanged')
    paths=[worker.HERE/(worker.PREFIX+name+'-v4.py')
        for name in ('binding','worker','controller','root','PREP-build','CPUproof')]
    paths += [predecessor,proof_path,Path(worker.prior.__file__),
        worker.HERE/(worker.PREFIX+'root-v3.py'),worker.QUEUE_SOURCE,worker.QUEUE_PREDECESSOR_SOURCE]
    for path in paths:
        worker.require(path.stat().st_size<2**20,'Only bounded source/compact metadata')
        digest=worker.sha(path)
        worker.require(str(path) not in plan['source_sha256'] or plan['source_sha256'][str(path)]==digest,
            'Every inherited pin remains unchanged')
        plan['source_sha256'][str(path)]=digest
    for path,digest in proof['source_sha256'].items():
        worker.require(worker.sha(path)==digest,'Fresh routing proof sources')
    # Exercise exact PREP/AP equality without writing or granting authority.
    admitted=dict(plan,default_off=False,dispatch_allowed=True,root_admission={'admitted':True})
    worker.validate_plan(plan,admitted)
    return plan

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:worker.write(worker.PREP,build())
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"authority_calls":0}')
