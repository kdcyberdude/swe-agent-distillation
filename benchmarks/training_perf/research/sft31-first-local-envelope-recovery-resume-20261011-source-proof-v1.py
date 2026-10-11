"""Actual helper AP -> actual factory Capture -> unchanged install/export RAM contract."""
import ast
import contextlib
from copy import deepcopy
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-first-local-envelope-recovery-resume-20261011-'
OLD = 'sft31-placement-replay-first-local-divergence-prep-resume-20261011-'
READ = Path.read_bytes
cache = {}; bytes_read = 0

def require(value, message):
    if not value: raise ValueError(message)

def read(path):
    global bytes_read
    path = Path(path).absolute(); stat = path.stat()
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    require(path.suffix in ('.py', '.json', '.md') and stat.st_size <= 2*2**20,
            'Only source/bounded immutable metadata')
    if str(path) in cache:
        require(cache[str(path)][0] == identity, 'Cached source unchanged'); return cache[str(path)][1]
    require(bytes_read + stat.st_size <= 32*2**20, '32MiB source cap')
    raw = READ(path); bytes_read += len(raw); cache[str(path)] = (identity, raw); return raw

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module

def rejected(callback):
    try: callback()
    except (ValueError, AssertionError, KeyError): return
    raise AssertionError('Required negative')

def setup_controls(old, arm, plan, example, capture):
    raw = read(HERE/(OLD+'source-proof-v1.py')).decode()
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'observer_controls')
    source = ast.get_source_segment(raw, node)
    changes = (
        ("plan = dict(original_corpus={'batches': [batch]}, numerical_capture={'contract': prep['capture_contract']})", 'plan = actual_plan'),
        ('device = Device(4)', 'device = Device(actual_rank)'),
        ('runtime = NS(rank=4,', 'runtime = NS(rank=actual_rank,'),
        ("capture = observer.Capture('control', plan, '/RAM/diagnostic', batch['per_rank'][4])",
         "capture = actual_capture\n    capture.output = observer.Path('/RAM/diagnostic')"),
        ("'/RAM/diagnostic', 4)", "'/RAM/diagnostic', actual_rank)"),
        ("RAMPath.files['/RAM/diagnostic/rank4.first-local.json']", "RAMPath.files[f'/RAM/diagnostic/rank{actual_rank}.first-local.json']"),
        ("failed = observer.Capture('control', plan, '/RAM/failure', batch['per_rank'][4])", "failed = observer.Capture(actual_arm, plan, '/RAM/failure', actual_example)"),
        ("wrong = observer.Capture('candidate', plan, '/RAM/wrong', batch['per_rank'][4])",
         "wrong = observer.Capture('candidate' if actual_arm == 'control' else 'control', plan, '/RAM/wrong', actual_example)"),
        ("metadata = json.loads(RAMPath.files[f'/RAM/diagnostic/rank{actual_rank}.first-local.json'])",
        "metadata = json.loads(RAMPath.files[f'/RAM/diagnostic/rank{actual_rank}.first-local.json'])\n        exported_records[actual_arm] = deepcopy(metadata)"))
    modified = source
    for before, after in changes:
        require(before in modified and after not in modified, 'Exact retained RAM fixture seam: '+before)
        modified = modified.replace(before, after)
    inverse = modified
    for before, after in reversed(changes): inverse = inverse.replace(after, before)
    require(inverse == source, 'Whole retained fixture inverse; only actual constructor/AP/rank inputs')
    exported = {}
    scope = {**vars(old), 'actual_plan': plan, 'actual_example': example, 'actual_capture': capture,
        'actual_arm': arm, 'actual_rank': 4 if arm == 'control' else 5, 'exported_records': exported}
    exec(compile(modified, __file__+':actual_factory_capture_fixture_inverse', 'exec'), scope)
    return scope['observer_controls'], exported

def identity_negatives(old, observer, prep, arm, plan, example):
    probes = [('repo', lambda p, e: p['original_corpus']['batches'][0]['per_rank'][4].update(repo='foreign')),
        ('index', lambda p, e: e.update(original_example_index=3)),
        ('global_hash', lambda p, e: e.update(unchanged_global_batch_sha256='0'*64)),
        ('represented_hash', lambda p, e: e.update(input_ids_sha256='0'*64))]
    for name, probe in probes:
        bad_plan, bad_example = deepcopy(plan), deepcopy(example)
        capture = observer.Capture(arm, bad_plan, '/RAM/reject-'+name, bad_example)
        if name == 'repo':
            # Freeze the valid constructor target before corrupting the claimed corpus repo.
            capture.target = deepcopy(plan['original_corpus']['batches'][0]['per_rank'][4])
        probe(bad_plan, bad_example)
        control, exported = setup_controls(old, arm, bad_plan, bad_example, capture)
        rejected(lambda: control(observer, prep))
        require(not capture.exported and not exported and not capture.values and not capture.handles,
                'Candidate identity corruption stops before native execution/hooks/export: '+name)
    return len(probes)

def postcheck(observer, plan, arm, base, selected_record):
    active = '/RAM/diagnostic'; records = {}; sizes = {}; writes = []
    selected_rank = 4 if arm == 'control' else 5
    batch = plan['original_corpus']['batches'][0]
    for rank in range(6):
        row = deepcopy(selected_record); row['rank'] = rank; row['selected'] = rank == selected_rank
        row['original_example'] = (base.worker._placement.witness(base.worker._placement.prior.load_policy(), 0, rank)
            if arm == 'candidate' else batch['per_rank'][rank])
        if rank != selected_rank:
            row.update(tensors=[], captured_tensor_bytes=0, payload=None)
        else:
            row['payload']['bytes'] = row['captured_tensor_bytes']+4096
            # Declared producer/stat metadata fixture only; no payload/hash evidence is earned.
            sizes[row['payload']['path']] = row['payload']['bytes']
        path = active+f'/rank{rank}.first-local.json'
        encoded = json.dumps(row, allow_nan=False).encode(); records[path] = encoded; sizes[path] = len(encoded)
    class MetaPath:
        def __init__(self, path): self.path = str(path)
        def __str__(self): return self.path
        def __truediv__(self, name): return MetaPath(self.path+'/'+str(name))
        def is_symlink(self): return False
        def is_file(self): return self.path in sizes
        def stat(self): return NS(st_size=sizes[self.path])
    old_path, old_read, old_write = observer.Path, base.worker.read, base.worker.write
    observer.Path = MetaPath
    base.worker.read = lambda path: json.loads(records[str(path)])
    base.worker.write = lambda path, value: writes.append((str(path), value))
    try:
        observer.verify(active, plan, arm, base.worker)
        require(len(writes) == 1 and writes[0][1]['passed'] and not writes[0][1]['independent_payload_SHA'],
                'Actual outer-AP metadata verifier accepts producer/stat fixture only')
        path = active+f'/rank{selected_rank}.first-local.json'; original = records[path]
        probes = [lambda r: r.update(numerical_qualified=True),
            lambda r: r.update(original_phase_order=['forward']),
            lambda r: r.update(qv_source_sha256='0'*64),
            lambda r: r['tensors'].pop(),
            lambda r: r['tensors'][0].update(shape=[1]),
            lambda r: r['original_example'].update(instance_id='foreign'),
            lambda r: r.update(captured_tensor_bytes=1)]
        for probe in probes:
            row = json.loads(original); probe(row); records[path] = json.dumps(row).encode()
            before = len(writes); rejected(lambda: observer.verify(active, plan, arm, base.worker))
            require(len(writes) == before, 'Corruption cannot publish metadata closure')
        records[path] = original
    finally:
        observer.Path, base.worker.read, base.worker.write = old_path, old_read, old_write
    return len(probes)

def check():
    began = time.monotonic(); outcomes = {}; negatives = 0
    prepare = load(HERE/(PREFIX+'prepare-v1.py'), 'envelope_prepare')
    prep = prepare.build()
    old_proof = load(HERE/(OLD+'source-proof-v1.py'), 'retained_observer_fixture')
    fixture_raw = read(HERE/'sft31-placement-replay-numerical-root-dispatch-prep-resume-20261011-source-proof-v1.py').decode()
    prior = "PREFIX='sft31-placement-replay-numerical-root-dispatch-prep-resume-20261011-'"
    require(fixture_raw.count(prior) == 1, 'One actual helper fixture family seam')
    fixture_scope = {'__file__': __file__, '__name__': 'retained_root_fixture'}
    exec(compile(fixture_raw.replace(prior, "PREFIX='"+PREFIX+"'", 1), __file__+':retained_helper_fixture_inverse', 'exec'), fixture_scope)
    for arm, rank in [('control', 4), ('candidate', 5)]:
        worker = load(HERE/(PREFIX+'worker-v1.py'), 'envelope_worker_'+arm)
        helper = load(HERE/(PREFIX+'assemble-v1.py'), 'envelope_helper_'+arm)
        saved = {key: vars(worker)[key] for key in ('Path', 'sha', 'load')}
        fx = fixture_scope['fixture'](helper, worker, prep, arm)
        try:
            with contextlib.redirect_stdout(io.StringIO()): fx.run()
            issued = json.loads(fx.files[str(worker.APS[arm])])
            require(issued['numerical_capture']['contract'] == prep['capture_contract'] and fx.calls['MF_validate'] == 1,
                    'Exact actual helper/main/admission/manifest creates real outer contract')
        finally: vars(worker).update(saved)
        os.environ['LOCAL_RANK'] = str(rank)
        base = worker.provider(prep, arm); earned = json.loads(read(prep['arms'][arm]['AP']['path']))
        require('numerical_capture' not in earned, 'Actual inherited mathematical plan has no envelope')
        require(all(issued[key] == value for key, value in earned.items()
                if key not in {'schema', 'job_label', 'source_sha256'}), 'All original protected mathematical fields remain')
        route = worker.build_route(arm, issued, earned, base, HERE/(PREFIX+'NO_ACTUAL_OUTPUT'), prep)
        capture = route.numerical_capture
        require(capture.plan is issued and capture.plan['numerical_capture']['contract'] == prep['capture_contract'],
                'Actual ready-capture constructor receives actual admitted outer AP')
        observer = load(HERE/(PREFIX+'observer-v1.py'), 'envelope_observer_'+arm)
        require(observer._alias_inverse == observer._original_alias and len(observer._changes) == 1,
                'Whole observer inverse; only exact candidate witness/original identity join')
        # The original failed factory is replayed with the same issued AP and actual earned AP.
        old_worker = load(HERE/(OLD+'worker-v1.py'), 'held_old_worker_'+arm)
        old_route = old_worker.build_route(arm, issued, earned, base, HERE/(PREFIX+'NO_ACTUAL_OUTPUT'), prep)
        require(old_route.numerical_capture.plan is earned, 'V1 actual factory still lacks the contract')
        control, _ = setup_controls(old_proof, arm, issued, capture.example, old_route.numerical_capture)
        try: control(observer, prep)
        except KeyError as error:
            require(error.args == (('numerical_capture',) if arm == 'control' else ('repo',)),
                    'Exact observed control failure / unlaunched candidate identity failure'); negatives += 1
        else: raise AssertionError('V1 absent-envelope control must fail before native execution')
        control, exported = setup_controls(old_proof, arm, issued, capture.example, capture)
        result = control(observer, prep)
        require(capture.exported and exported[arm]['qv_source_sha256'] == issued['numerical_capture']['contract']['qv_source_sha256'],
                'Actual factory Capture installs and exports exact outer contract')
        cref = prep['arms'][arm]['controller']; native_controller = load(cref['path'], 'native_postcheck_'+arm)
        negatives += postcheck(observer, issued, arm, native_controller, exported[arm])
        if arm == 'candidate':
            negatives += identity_negatives(old_proof, observer, prep, arm, issued, capture.example)
        require(worker._alias_inverse == worker._original_alias and worker._inverse == worker._original,
                'Whole owned identity and single constructor-argument inverse')
        outcomes[arm] = dict(rank=rank, constructor_plan_identity=True, install_export_outer_postcheck=True,
            MF_validated=True, original_protected_fields_preserved=True, observer_controls=result)
    for suffix in ('worker-v1.py', 'controller-v1.py', 'assemble-v1.py'):
        argv = sys.argv
        try:
            sys.argv = [str(HERE/(PREFIX+suffix))]
            with contextlib.redirect_stdout(io.StringIO()) as output:
                exec(compile(read(HERE/(PREFIX+suffix)), str(HERE/(PREFIX+suffix)), 'exec'),
                    {'__file__': str(HERE/(PREFIX+suffix)), '__name__': '__main__'})
            require(json.loads(output.getvalue())['default_off'], 'Physical defaultoff before providers')
        finally: sys.argv = argv
    require(not set(sys.modules)&{'torch', 'triton', 'numpy', 'safetensors'}, 'No actual framework imports')
    return dict(schema='sft31_first_local_envelope_recovery_source_proof_v1', source_review_passed=True,
        gates=['Exact actual helper/main/admission/manifest RAM constructor',
            'Actual issued AP -> real factory Capture -> unchanged install/export',
            'V1 actual control missing numerical_capture and candidate missing repo source guards reproduced',
            'All40 source components/lifetimes and outer AP source/count/quality postcheck RAM',
            'Whole source inverse and unchanged native math/endpoint/resources',
            'Physical defaultoff'], negative_controls=negatives, arms=outcomes,
        source_metadata_bytes_read=bytes_read, elapsed_seconds=time.monotonic()-began,
        RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        actual_payload_bytes_read=0, actual_GPU_calls=0, actual_framework_imports=0,
        all_qualification_held=True, new_actual_C0success_required=True,
        collaborator_scope='Exact serialized RAM source/cost/authority AP fixtures; native arithmetic bodies run on metadata tensor/device/serialization collaborators; postcheck is producer/stat metadata only. No actual authority, payload/header/SHA/format, CUDA or numerical claim.',
        unchanged_controls_reused='Frozen first-local7 gates and successful endpoint/root admission/count/order proofs; no broad repeated historical fixture')

def main():
    require(os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU44/empty CUDA')
    require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')), 'Math1')
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30)); signal.alarm(120)
    sys.dont_write_bytecode = True; sys.pycache_prefix = '/tmp/first-local-envelope-source-only-20261011'
    original_data = importlib.machinery.SourceFileLoader.get_data
    def source_data(loader, path):
        if str(path).startswith(str(HERE)):
            require(str(path).endswith('.py'), 'Mapped sibling source only'); return read(path)
        return original_data(loader, path)
    importlib.machinery.SourceFileLoader.get_data = source_data
    Path.read_bytes = lambda path: read(path) if str(path).startswith(str(ROOT)) else READ(path)
    original_text = Path.read_text
    Path.read_text = lambda path, *a, **kw: read(path).decode() if str(path).startswith(str(ROOT)) else original_text(path, *a, **kw)
    failure = next(HERE/(PREFIX+f'source-harness-failure-v{n}.json') for n in range(1, 100)
                   if not (HERE/(PREFIX+f'source-harness-failure-v{n}.json')).exists())
    allowed = {str(HERE/(PREFIX+'source-proof-v1.json')), str(failure)}
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path, mode = os.fsdecode(args[0]), args[1]
            if isinstance(mode, str) and any(c in mode for c in 'wax+'):
                require(path in allowed, 'Only own proof receipt writes')
            elif path.startswith(str(ROOT)):
                require(Path(path).suffix in ('.py', '.json', '.md'), 'No payload/header/archive/library reads')
    sys.addaudithook(audit)
    try: result = check()
    except BaseException as error:
        with open(failure, 'x') as handle:
            json.dump(dict(type=type(error).__name__, message=str(error), actual_payload_bytes_read=0), handle, indent=2)
        raise
    with open(HERE/(PREFIX+'source-proof-v1.json'), 'x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False); handle.write('\n')
    signal.alarm(0); print(json.dumps(result))

if __name__ == '__main__': main()
