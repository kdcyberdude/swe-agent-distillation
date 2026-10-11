"""One held original smallSFT600 plan; no admission or framework calls."""
import ast
import copy
from pathlib import Path
worker = __import__('baseline32k-small-SFT600-observer-query600-worker-v1')
PREFIX = 'baseline32k-small-SFT600-observer-query600-'


def build(*, include_proof=True):
    plan = copy.deepcopy(worker.read(worker.origin.PREP))
    native = worker.HERE/'baseline32k-small-sft-readout-v3.json'
    probe = worker.HERE/'baseline32k-event-completion-probe-actual-readout-v1.json'
    worker.require(worker.read(native)['operational_training_complete'] and worker.read(probe)['passed'],
        'Actual original small600 and short operation-query evidence; all6 overhead remains unknown')
    plan.update(schema='baseline32k_small_SFT600_query600_PREP_v1', job_label='baseline32k-small-SFT600-original-query600-v1',
        observer=worker.OBSERVER, timeout_seconds=850, default_off=True, dispatch_allowed=False,
        source_scope='Original current smallSDPA/frozenMLP1024/nativeSFT objective, resetwarmup and unchanged continuous>=600 Adam/DDP loop.',
        actual_native600=dict(path=str(native), sha256=worker.sha(native)),
        actual_short_query_probe=dict(path=str(probe), sha256=worker.sha(probe)),
        dispatch_hold_reasons=['Root source/model/current all6 owner/lease/queue/disk admission; after current large600 closure only.'],
        budget_basis=dict(worker_seconds=800, controller_seconds=830, queue_seconds=850, original_PM_seconds=645,
            CPU_threads=26, host_max_RAM_GiB=128, GPUs=list(range(6)), physical6_excluded=True,
            passive_output_reserve_bytes=2*2**30, diagnostic_output_reserve_bytes=256*2**20, retained_disk_headroom_bytes=8*2**30,
            expected_cost='Original~35.7s resetwarmup+>=600 measured native loop; previous607.237 measureds. Actual all6 query overhead/last-update overshoot unknown.',
            decision='Resolve original small baseline useful-work600/minutely bounds and counter coverage gaps; no gain/numerical/quality promotion.'),
        fine_shared_KV_VJP_timing='unknown', passive_counter_energy_join='Original PM collector/telemetry unchanged; finalization and common-window energy coverage need actual closed evidence.')
    files = [worker.HERE/(PREFIX+name+'-v1.py') for name in ('worker', 'controller', 'PREP-build', 'CPUproof')]
    files += [native, probe, worker.origin.PREP, worker.NATIVE,
        worker.HERE/'baseline32k-SFT600-observer-v1.py', worker.HERE/'baseline32k-event-completion-observer-v1.py',
        worker.HERE/'baseline32k-small-sft-mlp-chunks-v1.py',
        worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py']
    seen=set();todo=list(files)
    while todo:
        path=todo.pop().resolve()
        if path in seen:continue
        seen.add(path)
        if path.suffix != '.py':continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == '__import__' \
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                imported=worker.HERE/(node.args[0].value+'.py')
                if imported.is_file():todo.append(imported)
    plan['source_sha256'].update({str(path):worker.sha(path) for path in seen})
    if include_proof:
        proof=worker.HERE/(PREFIX+'CPUproof-v1.json')
        plan['source_sha256'][str(proof)]=worker.sha(proof)
        plan['source_only_query_proof']=dict(path=str(proof), sha256=worker.sha(proof))
    return plan


if __name__ == '__main__':
    worker.write(worker.PREP, build())
    print(worker.origin.json.dumps(dict(default_off=True, PREP_sha256=worker.sha(worker.PREP), AP_or_dispatch=False)))
