"""Independent CPU-only caller/factory/RPC review; no generated actor executes."""
import ast
import copy
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT / 'benchmarks/training_perf/research'
P = 'e2b-grpo-current-native-graph-profile-next-resume-20261011-'
O = 'e2b-grpo-current-native-graph-profile-independent-resume-20261011-'
WORKER = H / (P + 'worker-v1.py')
PREP = H / (P + 'preparation-v1.json')
REPORT = H / (O + 'review-v1.json')
READ_BYTES = 0


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(path):
    path = Path(path)
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=digest(raw))


def load(path):
    m = ModuleType('_independent_native_profile_' + path.stem)
    m.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), 'exec'), vars(m))
    return m


def audit(event, args):
    global READ_BYTES
    if event == 'import':
        require(args[0].split('.')[0] not in ('torch', 'vllm', 'triton', 'numpy'), 'No framework imports')
    if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(args[0]))
    mode, flags = args[1], args[2]
    writing = isinstance(mode, str) and any(c in mode for c in 'wax+')
    writing = writing or isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
    if writing:
        require(str(path).startswith('/tmp/e2b-native-profile-independent-') or path in (REPORT, H / (O + 'review-v1.md')), 'No reserved or canonical actor output writes')
        return
    if path.is_relative_to(ROOT):
        require(path.suffix in ('.py', '.json', '.md') and not any(t in str(path) for t in ('trace.json', 'safetensors', '/models/', '/sources/')), 'Source and compact metadata only')
        size = path.stat().st_size
        require(size <= 2**21 and READ_BYTES + size <= 32*2**20, 'Source review read cap before open')
        READ_BYTES += size


def main():
    started = time.perf_counter()
    require(os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU45/empty CUDA')
    require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')), 'Math1')
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(H))
    sys.addaudithook(audit)
    prep = json.loads(PREP.read_bytes())
    author_proof = H / (P + 'source-proof-v1.py')
    author_result = H / (P + 'source-proof-v1.json')
    inherited_review = H / 'e2b-grpo-private-expand-actor-independent-resume-20261011-review-v1.json'
    prior = json.loads(inherited_review.read_bytes())
    original_prep = json.loads(Path(prep['original_actor_preparation']['path']).read_bytes())
    expected127 = {**original_prep['source_sha256'], prep['original_actor_preparation']['path']: prep['original_actor_preparation']['sha256']}
    require(len(expected127) == 127 and prep['original_actor_source_sha256'] == expected127, 'Exact original127 source map')
    require(all(prior['reviewed_source_sha256'][p] == d for p, d in original_prep['source_sha256'].items()) and prior['source_review_passed'] is True, 'Retained independently earned126 providers')
    require(prep['source_sha256'] == {**expected127, **prep['added_profile_source_sha256']}, 'Exact independent profile source union')
    class SourceOnlySiblings(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path=None, target=None):
            source = H / (fullname + '.py')
            if source.is_file():
                require(str(source) in prep['source_sha256'], 'Mapped original sibling source')
                return importlib.util.spec_from_file_location(fullname, source, loader=self)
        def create_module(self, spec):
            return None
        def exec_module(self, module):
            path = Path(module.__spec__.origin)
            raw = path.read_bytes()
            require(digest(raw) == prep['source_sha256'][str(path)], 'Exact source-only sibling import')
            module.__file__ = str(path)
            exec(compile(raw, str(path), 'exec'), vars(module))
    finder = SourceOnlySiblings()
    sys.meta_path.insert(0, finder)
    added_pins = {}
    for path, value in prep['added_profile_source_sha256'].items():
        if Path(path).name.startswith(P):
            require(Path(path).stat().st_mode & 0o222 == 0, 'Frozen owned profile provider')
        item = pin(path)
        require(item['sha256'] == value, 'Fresh exact profile source bytes')
        added_pins[path] = item
    require(json.loads(author_result.read_bytes())['source_preparation_passed'] is True, 'Frozen author source proof')
    reviewed = dict(prep['source_sha256'])
    packet = {}
    for path in (PREP, author_result, inherited_review, H / (O + 'cost-v1.json'), Path(__file__)):
        item = pin(path)
        packet[str(path)] = item
        reviewed[str(path)] = item['sha256']
    proof = load(author_proof)
    native_profile = proof.native_profiler_controls()
    require(native_profile['model_step_positions'] == list(range(8, 24)), 'Actual native delay8/max16 source scope')
    worker = proof.load_worker()
    original_fixture = proof.fixture

    def same_published_map(ns, output):
        data = original_fixture(ns, output)
        prep0, plan, permit, permit_ref, metadata, objects = data
        def repin(ref, value):
            raw = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
            objects[ref['path']] = (value, raw)
            return dict(path=ref['path'], bytes=len(raw), sha256=digest(raw))
        row = objects[permit['independent_review']['path']][0]
        row['reviewed_source_sha256'] = dict(reviewed)
        permit['independent_review'] = repin(permit['independent_review'], row)
        row = objects[permit['root_source_admission']['path']][0]
        row['independent_review'] = permit['independent_review']
        permit['root_source_admission'] = repin(permit['root_source_admission'], row)
        permit_ref = repin(permit_ref, permit)
        return prep0, plan, permit, permit_ref, metadata, objects

    proof.fixture = same_published_map
    negatives = []
    with tempfile.TemporaryDirectory(prefix='e2b-native-profile-independent-', dir='/tmp') as temp:
        temp = Path(temp)
        try:
            observed = proof.physical(WORKER.read_bytes(), temp / 'physical')
        finally:
            proof.fixture = original_fixture
        require(observed['original_current_gate_invocations'] == 1, 'Actual physical main/factory path once')
        code, namespace = observed['composed_source'], observed['namespace']
        provenance = namespace['_source_fork']()
        require(provenance['actual_profile_entry'] == str(WORKER) and provenance['actual_profile_entry_sha256'] == pin(WORKER)['sha256'] and provenance['composed_profile_source_sha256'] == digest(code.encode()), 'Truthful generated source provenance')
        actor = worker['load'](worker['ACTOR'], worker['ACTOR_SHA'])
        graph = actor.graph_provider()
        original, base = actor.fork_source(graph)
        restored = code
        for before, after in reversed(provenance['artifact_stat_seams']):
            require(restored.count(after) == 1, 'Unique artifact inverse')
            restored = restored.replace(after, before, 1)
        for before, after in reversed(provenance['profile_seams']):
            require(restored.count(after) == 1, 'Unique profile inverse')
            restored = restored.replace(after, before, 1)
        require(restored == original and provenance['original_private_actor_source'] == base, 'Whole original body inverse: only three profile and two stat seams')
        plan = observed['arm_plan']
        packet0 = json.loads(Path(plan['original_eight_request_packet']['path']).read_bytes())
        argv = namespace['_profile_actor_command'](packet0, 'graph', temp / 'native')
        require(argv[:-2] == actor.actor_command(graph, packet0) and argv[-2] == '--profiler-config', 'Actual native command unchanged plus profile config')
        try:
            namespace['_profile_actor_command'](packet0, 'eager', temp / 'native')
        except ValueError:
            negatives.append('non_graph_arm')
        else:
            raise AssertionError('non_graph_arm')
        tree = ast.parse(code)
        run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
        rpc = next(n for n in run.body if isinstance(n, ast.FunctionDef) and n.name == 'rpc')
        calls, writes = [], []
        def http(path, value, timeout):
            calls.append((path, value, timeout))
            return {'results': [{'strict_RAM_ack': True}]}, '{}', 200
        ns = dict(http=http, write=lambda *args: writes.append(args), require=require)
        exec(compile(ast.get_source_segment(code, rpc), str(WORKER) + ':actual-RPC', 'exec'), ns)
        for args in ([True, 'E2B_GRAPH_DECODE_DIAGNOSTIC'], [False]):
            ns['rpc']('profile', args, temp / 'RPC.json')
        require([x[1]['args'] for x in calls] == [[True, 'E2B_GRAPH_DECODE_DIAGNOSTIC'], [False]] and all(x[0] == '/collective_rpc' and x[1]['method'] == 'profile' and x[2] == 35 for x in calls), 'Actual nested RPC source and exact request')
        ns['http'] = lambda *_: ({'results': []}, '{}', 500)
        try:
            ns['rpc']('profile', [True, 'E2B_GRAPH_DECODE_DIAGNOSTIC'], temp / 'RPC.json')
        except ValueError:
            negatives.append('RPC_HTTP_failure')
        else:
            raise AssertionError('RPC_HTTP_failure')
        w = proof.load_worker()
        _, _, permit, permit_ref, _, objects = same_published_map(w, temp / 'gate')
        w['profile_gate'](permit, permit_ref, temp / 'gate')
        for field, value in [('arm', 'candidate'), ('profile_source_sha256', {**permit['profile_source_sha256'], '/unexpected/source.py': '0'*64}), ('fresh_dispatch', {}), ('automatic_promotion', True)]:
            bad = copy.deepcopy(permit); bad[field] = value
            try:
                w['profile_gate'](bad, permit_ref, temp / 'gate')
            except (ValueError, KeyError):
                negatives.append(field)
            else:
                raise AssertionError(field)
    old_argv = sys.argv[:]
    try:
        sys.argv = [str(WORKER)]
        exec(compile(WORKER.read_bytes(), str(WORKER), 'exec'), dict(__name__='__main__', __file__=str(WORKER)))
    finally:
        sys.argv = old_argv
    report = dict(schema='independent_current_native_graph_profile_source_review_v1', source_review_passed=True, gates=10, blockers=[], negative_controls=negatives, reviewed_source_sha256=reviewed, packet=packet, freshly_hashed_profile_providers=added_pins, native_profiler_source_control=native_profile,
        exact_original_actor_source_count=127, original126_provider_proof_reused=pin(inherited_review), physical_entry_once=True, physical_generated_actor_run_executed=False, current_gate_scope='Exact unchanged source and original127 arguments; previously earned full body reused via declared metadata collaborator in physical fixture.', published_map_equals_RAM_review_map=True, whole_body_inverse='Three profiler source seams plus two sampled artifact-stat seams only; original actor cleanup, sampler/q/RNG/request and graph policy unchanged.', RPC_scope='Actual nested RPC callable executed with strict RAM HTTP only.', metadata_stage=True, raw_trace_independent_hash=False, actual_capture_fit_trace_hash_attribution_quality_comparison='HELD', actual_actor_framework_GPU_services_locks_leases_payload_header_DSO_trace_archive_calls=0,
        cost=dict(cpu=45, math_threads=1, CUDA_VISIBLE_DEVICES='', RAM_limit_bytes=2**30, wall_seconds=time.perf_counter()-started, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, source_compact_metadata_bytes=READ_BYTES))
    with REPORT.open('x') as f:
        json.dump(report, f, indent=2, sort_keys=True); f.write('\n')
    md = 'SOURCE PASS10: physical main reaches the actual frozen factory once; exact native command and actual nested profile RPC bodies pass RAM controls. The installed native class has the declared delay8/max16 scope under kernel-free callbacks. The whole generated source restores to the original actor with only three profiler and two sampled artifact-stat seams. The original127 plan remains exact and separate from fresh profile authority. Full original actor gates are reused from the retained independent126-provider review.\n\nNo generated actor run, framework, GPU, service, lock, lease, header, DSO or payload action occurred. Capture fit, native buffered export, raw hash/content/correlation, attribution, comparison, quality and whole GRPO cycle remain held.\n'
    with (H / (O + 'review-v1.md')).open('x') as f:
        f.write(md)
    sys.meta_path.remove(finder)
    print(json.dumps(dict(source_review_passed=True, gates=10, negative_controls=len(negatives), logical_source_metadata_bytes=READ_BYTES, wall_seconds=report['cost']['wall_seconds'])))


if __name__ == '__main__':
    main()
