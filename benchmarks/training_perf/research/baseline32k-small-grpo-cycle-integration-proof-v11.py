"""Actual prefix11 source routes; RAM-only row fixtures, no payload or authority."""
import ast
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-small-grpo-cycle-'
OUT = HERE/(PREFIX+'integration-proof-v11.json')
ROOT = HERE.parents[2]
REAL_PREFIX = ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task46-prefix-v1/prefix.json'


def ref(path):
    path = Path(path)
    assert path.stat().st_size <= 2**20, 'Compact source/metadata only'
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def load(path):
    spec = importlib.util.spec_from_file_location('_prefix11_proof_'+path.stem, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def cells(fn):
    return dict(zip(fn.__code__.co_freevars, (x.cell_contents for x in fn.__closure__ or ())))


def review():
    began = time.monotonic()
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    sys.path.insert(0, str(HERE))
    entry_path = HERE/(PREFIX+'entry-v11.py')
    entry = load(entry_path).configure()
    outer = cells(entry.install)
    resume = outer['resume']; native_resume = resume.module()
    inner = cells(outer['original_install']); carry = inner['carry']
    binder = load(HERE/'baseline32k-small-grpo-task46-binder-v1.py')
    prior = carry.prior_binding()
    prefix_ref = ref(REAL_PREFIX)
    prefix = json.loads(REAL_PREFIX.read_text())
    assert prefix_ref['sha256'] == '031054e1b389ae60dc49361cbdeeb2ffd1dc8e7ea82fcf4d2f86a2f1f95766ec'
    packet_path = HERE/(PREFIX+'packet-HELD-v9.json')
    ref(packet_path); packet = json.loads(packet_path.read_text())
    assert packet['default_off'] and not packet['dispatch_admitted'] and 'current_boot_authority' not in packet
    packet['cycle_id'] = prefix['logical_cycle_id']
    packet['baseline_binding']['resume_epoch'] = dict(prefix=prefix_ref,retained_indices=list(range(5)),new_indices=[5])
    paths = [entry_path,HERE/(PREFIX+'learner-v11.py'),HERE/(PREFIX+'launch-v11.py'),
             HERE/(PREFIX+'admit-v11.py'),Path(resume.__file__),Path(__file__).resolve()]
    sources = {str(p):ref(p)['sha256'] for p in paths}
    packet['source_sha256'].update(prefix['required_source_sha256'])
    packet['source_sha256'].update(sources)
    packet['source_sha256'][prefix_ref['path']] = prefix_ref['sha256']
    unchanged = copy.deepcopy(packet)
    entry._task46_gate(packet); carry.gate(packet)
    assert packet == unchanged, 'Task-gate normalization cannot mutate actual authority packet'
    # Only the raw-row loader is stubbed. Real prefix metadata and source inverse remain actual.
    rows = [dict(attempt_index=i,seed=prefix['seeds'][i],cycle_id=prefix['logical_cycle_id'],
                 task_id=prefix['task_id'],actor_identity=prefix['actual_old_actor_identity']) for i in range(5)]
    native_resume.prefix = lambda _packet: (prefix,rows)
    original_admission = entry.admission_module
    def admission_module():
        value = original_admission(); value.current_gate = lambda *args, **kwargs: None
        return value
    entry.admission_module = admission_module
    counts = dict(original_install=0,carry_bind=0,resume_core_bind=0)
    codes = {inner['original_install'].__code__:'original_install',carry.bind.__code__:'carry_bind',
             native_resume.bind_core.__code__:'resume_core_bind'}
    def count(frame,event,arg):
        if event == 'call' and frame.f_code in codes: counts[codes[frame.f_code]] += 1
    sys.setprofile(count)
    try: runtime = entry.prepared(packet)
    finally: sys.setprofile(None)
    assert counts == dict(original_install=1,carry_bind=1,resume_core_bind=1)
    scope = runtime.main.__globals__
    original_collect = cells(runtime.Parent._collect)['original']
    assert original_collect.__globals__ is runtime.Parent._learner_phase.__globals__ is scope
    assert 360 in original_collect.__code__.co_consts and 120 not in original_collect.__code__.co_consts
    assert scope['__file__'] == str(entry_path) and scope['LEARNER'] == HERE/(PREFIX+'learner-v11.py')
    assert scope['ENTRY'] == HERE/'e2b_actor_chat_entry_v1.py' and scope['_offpolicy_collect'] is entry.collector_run
    before = dict(counts)
    sys.setprofile(count)
    try: _,learner = entry.install(admission_module(),packet)
    finally: sys.setprofile(None)
    assert {k:counts[k]-before[k] for k in counts} == dict(original_install=1,carry_bind=1,resume_core_bind=1)
    phase,api = learner.prepared(),learner.core()
    assert phase._run_admitted.__globals__['_carry_prior_skip'] is carry.module().carry
    assert phase._run_admitted.__code__.co_names.count('_carry_prior_skip') == 1 and phase.core() is api
    private = api.validate_group.func.__globals__['_private']()
    assert private._resume_epoch_prefix_sha256 == prefix_ref['sha256']
    private._resume_epoch_check(rows[4],4,packet['identity'],packet['cycle_id'])
    assert prior['optimizer_steps'] == 0 and len(prior['consumed_groups']) == 3
    reached = {}
    class BeforeWorkerBody(Exception): pass
    def stop(frame,event,arg):
        if event == 'call' and frame.f_code.co_name == 'run' and frame.f_globals.get('__file__') == str(HERE/'e2b_public_episode_worker_v1.py'):
            episode = frame.f_globals['collect_attempt'].__globals__
            assert episode['ORIGINAL_EPISODE'] == binder.SOURCE and episode['UPSTREAM_EVIDENCE'] == binder.UPSTREAM
            assert episode['EPISODE_SOURCE'] == Path(binder.__file__)
            reached.update(worker=frame.f_globals['__file__'],original_episode=str(episode['ORIGINAL_EPISODE']),
                           upstream=str(episode['UPSTREAM_EVIDENCE']),episode_source=str(episode['EPISODE_SOURCE']))
            raise BeforeWorkerBody()
    with tempfile.TemporaryDirectory(prefix='prefix11-RAM-only-') as directory:
        parent = SimpleNamespace(output=Path(directory),gate=lambda:None)
        for i in range(5): assert runtime.Parent._collect(parent,i,packet['identity'],packet['cycle_id']) is rows[i]
        assert len(list(Path(directory).iterdir())) == 5
        output = Path(directory)/'attempt5'
        sys.setprofile(stop)
        try: scope['_offpolicy_collect'](packet,5,output)
        except BeforeWorkerBody: pass
        finally: sys.setprofile(None)
        assert reached and not output.exists()
    admission = load(HERE/(PREFIX+'admit-v11.py')).prepared()
    assert 'preparation-v11.json' in admission.__code__.co_consts
    assert 'entry-v11.py' in admission.__code__.co_consts
    assert 'requests_7309' in admission.__code__.co_consts and 3660*10**9 in admission.__code__.co_consts
    assert "with_name('baseline32k-small-grpo-cycle-entry-v11.py')" in (HERE/(PREFIX+'learner-v11.py')).read_text()
    assert "HERE/'baseline32k-small-grpo-cycle-entry-v11.py'" in (HERE/(PREFIX+'launch-v11.py')).read_text()
    assert not any(x in sys.modules for x in ('torch','transformers','vllm','numpy','pynvml'))
    return dict(schema='baseline32k_small_GRPO_prefix11_actual_routes_CPU_proof_v1',passed=True,blockers=[],
        created_UTC=datetime.now(timezone.utc).isoformat(),source_sha256=sources,
        actual_prefix_metadata=prefix_ref,actual_original_collector_stop=reached,
        actual_parent_entry=scope['__file__'],actual_parent_learner=str(scope['LEARNER']),original_actor_ENTRY=str(scope['ENTRY']),
        parent_install_counts=dict(original_install=1,carry_bind=1,resume_core_bind=1),
        phase_install_counts=dict(original_install=1,carry_bind=1,resume_core_bind=1),
        packet_normalization_private_and_unmutated=True,prior_consumed_tasks=[31,40,43],prior_optimizer_steps=0,
        old_rows_identity_rebound=False,retained_indices=list(range(5)),new_indices=[5],logical_cycle_id=packet['cycle_id'],
        RAM_fixtures='Prefix row loader only: minimal identity/index metadata; not genuine GRPO rows or qualification evidence.',
        other_stub='Private current_gate only; no authority written or original worker body executed.',
        model_episode_density_resume_tensor_payload_reads=0,GPU_Docker_framework_network_calls=0,
        external_collector_seconds=360,original_diagnostic_seconds=120,phase_budgets=dict(parent=3300,update=900,restore=180),
        context_cap=32768,original_requests=8,original_generation_limit=512,original_tool_seconds=30,
        joined_whole_logical_cycle_time_unknown=True,quality_or_numerical_qualification=False,
        complete_map_source_review_passed=False,root_dispatch_authority=False,default_off=True,
        CPU_affinity=[44],RAM_MiB=512,seconds=time.monotonic()-began)


if __name__ == '__main__':
    if sys.argv[1:] != ['--review']: print('{"default_off":true,"GPU_calls":0}')
    else:
        resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20)); signal.alarm(30)
        value=review()
        with OUT.open('x') as stream: json.dump(value,stream,indent=2,allow_nan=False); stream.write('\n')
        print(json.dumps(dict(passed=True,seconds=value['seconds'],output=ref(OUT))))
