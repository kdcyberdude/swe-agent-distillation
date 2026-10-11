"""CPU-only admission namespace inverse; no authority/owner/GPU calls."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-small-grpo-cycle-'


def ref(path):
    path = Path(path)
    assert path.stat().st_size <= 2**20
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def proof():
    name = PREFIX+'admit-v10'
    spec = importlib.util.spec_from_file_location(name, HERE/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old, new = module.prior.admit.__code__, module.admit.__code__
    assert new.co_code == old.co_code
    assert new.co_names == old.co_names and new.co_varnames == old.co_varnames
    pairs = [(a,b) for a,b in zip(old.co_consts,new.co_consts) if a != b]
    assert pairs and all(b == module.routed(a) for a,b in pairs)
    for name in ('entry-v9.py', 'launch-v9.py'):
        assert name in new.co_consts
    assert 'preparation-v10.json' in new.co_consts
    assert 'review-v10.json' in new.co_consts
    assert 'baseline32k-small-grpo-TRAIN46-fullcycle-v10' in new.co_consts
    assert module.admit.__globals__['write'] is module.write
    assert module.write.__code__.co_consts.count('-v10.json') == 1
    assert 'baseline32k_small_TRAIN46_K6_20261011_v9' not in new.co_consts
    entry_path = HERE/(PREFIX+'entry-v9.py')
    spec = importlib.util.spec_from_file_location('_actual_metadata10_entry9', entry_path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    actual = entry.configure()
    helper = actual.admission_module()
    gate_consts = helper.authority_gate.__closure__
    # Wrapper calls the unchanged actual helper gate. Inspect its inherited code,
    # retaining the independent initial60s guard and3660s lifetime.
    original_gate = next(c.cell_contents for c in gate_consts
        if callable(c.cell_contents) and c.cell_contents.__name__ == 'authority_gate')
    assert 60*10**9 in original_gate.__code__.co_consts and 3660*10**9 in original_gate.__code__.co_consts
    assert 'initial' in original_gate.__code__.co_varnames
    old_authority = json.loads((HERE/(PREFIX+'authority-v9.json')).read_text())
    failure = HERE.parents[2]/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-grpo-TRAIN46-fullcycle-v9'
    receipt = json.loads((failure/'receipt.json').read_text())
    from datetime import datetime
    age = datetime.fromisoformat(receipt['finished_utc']).timestamp()-old_authority['issued_wall_time_ns']/1e9
    assert receipt['exit_code'] == 1 and age > 60
    assert not (failure/'worker').exists()
    result = dict(passed=True, blockers=[], metadata_only=True, dispatch_allowed=False,
        source_route_inverse_passed=True, retained_original_initial_freshness_seconds=60,
        actual_original_authority_lifetime_seconds=3660,
        retained_implementation_entry=ref(entry_path),
        retained_implementation_learner=ref(HERE/(PREFIX+'learner-v9.py')),
        retained_implementation_launcher=ref(HERE/(PREFIX+'launch-v9.py')),
        prior_source_controller_proof=ref(HERE/(PREFIX+'integration-proof-v9.json')),
        actual_gate_source_inspected=True, actual_gate_invoked=False,
        actual_failed_job_receipt=ref(failure/'receipt.json'),
        actual_failed_log=ref(failure/'log.txt'),
        failed9_authority=ref(HERE/(PREFIX+'authority-v9.json')),
        failed9_authority_age_at_closed_job_seconds=age,
        original_episode_started=False, earned_rows_reused=False,
        unchanged_consumed_task_numbers=[31,40,43],
        authority_issued=False, framework_GPU_Docker_model_payload_calls=0,
        scope='Exact admission function bytecode/body retained; only10 metadata and job label constants routed. Actual9 entry namespace and unchanged60s freshness gate inspected. Earned9 controller proof reused; no new runtime or quality qualification.')
    out = HERE/(PREFIX+'metadata-CPUproof-v10.json')
    with out.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(proof=ref(out), passed=True)))


if __name__ == '__main__':
    import os
    import resource
    import signal
    assert os.sched_getaffinity(0) == {44}
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    signal.alarm(30)
    proof()
