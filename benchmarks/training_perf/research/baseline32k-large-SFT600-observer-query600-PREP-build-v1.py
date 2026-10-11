"""Held single full600 plan; actual cheap clock screen, unchanged native recipe."""
import ast
import copy
from pathlib import Path
worker=__import__('baseline32k-large-SFT600-observer-query600-worker-v1')
HERE=worker.HERE;PREFIX='baseline32k-large-SFT600-observer-query600-'
SOURCE_NAMES=('binding','worker','controller','root','PREP-build','CPUproof')


def build(*,include_proof=True):
    plan=copy.deepcopy(worker.read(worker.held.PREP))
    capacity=HERE/'baseline32k-large-SFT600-observer-capacity-readout-v1.json'
    probe=HERE/'baseline32k-event-completion-probe-actual-readout-v1.json'
    worker.require(worker.sha(capacity)=='46802ee743172eacc09e936099c1fb5e7f5f21c01c50af9e8a461968692c2a1a'
        and worker.sha(probe)=='15428f8a822a6d0390b3738b40b1191ac80b6bc6742026d15dbdb2901078c92a',
        'Immutable earned original capacity and short operation-query evidence')
    worker.require(worker.read(capacity)['passed'] and worker.read(probe)['passed'],'Actual prerequisite screens passed')
    plan.update(schema='baseline32k_large_SFT600_query600_PREP_v1',job_label='baseline32k-large-SFT600-original-query600-v1',
        observer=worker.OBSERVER,timeout_seconds=1300,default_off=True,dispatch_allowed=False,
        dispatch_hold_reasons=['Fresh root all6 source/model/current-owner/lease/queue/disk admission and source review required.'],
        source_scope='One original reset warmup plus unchanged continuous native>=600 Adam loop; original unit FLOPs, fresh immutable events, fail-open capture.',
        actual_short_operation_clock_probe=dict(path=str(probe),sha256=worker.sha(probe)),
        actual_native_observer_capacity=dict(path=str(capacity),sha256=worker.sha(capacity)),
        event_stream_scope='Original Torch current-stream group/head FW and native grad return, existing raw transport waits/device fences; actual same begin/end stream checked. Internal stream closure remains subject to root source review.',
        passive_counter_energy_join='Original native collector unchanged; prior PM0 after_metrics start>end failure preserved. Actual DRAM/PCIe/power coverage unknown until closed current records.')
    plan['cost'].update(worker_seconds=1240,controller_seconds=1280)
    plan['budget_basis']=dict(worker_seconds=1240,controller_seconds=1280,queue_seconds=1300,
        original_PM_collector_seconds=1280,CPU_threads=26,host_max_RAM_GiB=128,
        GPUs=list(range(6)),physical6_excluded=True,original_allocator_bytes=22*2**30,
        passive_output_reserve_bytes=2*2**30,diagnostic_output_reserve_bytes=256*2**20,retained_disk_headroom_bytes=8*2**30,
        previous_capacity_seconds=476.297,previous_native_full_loop_seconds=676,
        expected_cost='One~240s original warmup plus native>=600 measured stop,~920s historical full wall; overhead/last-update overshoot unknown within1240 worker.',
        decision='Resolve continuous original baseline/common600 and conservative minutely useful FLOP/counter/power gaps; no numerical/training-quality/performance promotion.')
    files=[HERE/(PREFIX+n+'-v1.py') for n in SOURCE_NAMES]
    files += [capacity,probe,worker.held.PREP,HERE/'baseline32k-large-SFT600-observer-full600-CPUproof-v1.json',
        HERE/'baseline32k-large-SFT600-observer-full600-CPUproof-v1.py',
        HERE/'baseline32k-large-SFT600-observer-full600-PREP-build-v1.py',
        HERE/'baseline32k-event-completion-observer-v1.py',HERE/'baseline32k-event-completion-CPUproof-v1.py',
        HERE/'baseline32k-event-completion-CPUproof-v1.json',HERE/'baseline32k-event-completion-probe-readout-v1.py',
        HERE/'baseline32k-SFT600-event-envelope-design-v1.json']
    files += [worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch'/name for name in
        ('cuda/streams.py','include/c10/cuda/CUDAEvent.h','autograd/__init__.py','autograd/graph.py')]
    # Literal local import closure of both worker/controller and root routes.
    seen=set();todo=list(files)
    while todo:
        path=todo.pop()
        if path in seen:continue
        seen.add(path)
        if path.suffix!='.py':continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='__import__' \
                    and node.args and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str):
                imported=HERE/(node.args[0].value+'.py')
                if imported.is_file():todo.append(imported)
    plan['source_sha256'].update({str(path.resolve()):worker.sha(path) for path in seen})
    if include_proof:
        proof=HERE/(PREFIX+'CPUproof-v1.json')
        plan['source_sha256'][str(proof)]=worker.sha(proof)
        plan['source_only_query_proof']=dict(path=str(proof),sha256=worker.sha(proof))
    worker.validate_plan(plan,dict(plan,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True)))
    return plan


if __name__=='__main__':
    worker.write(worker.PREP,build())
    print(worker.native.json.dumps(dict(default_off=True,dispatch_allowed=False,PREP_sha256=worker.sha(worker.PREP))))
