"""Focused immutable reader successor; reserved outputs forbidden, no actual scans."""
import ast
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import ModuleType

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P = 'sft31-current-gate-up-base-cache-resume-20261010-'
BW = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'


def load(path, name):
    value = ModuleType(name); value.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), 'exec'), vars(value)); return value


def pin(path):
    path = Path(path).resolve(); raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def rejects(call):
    try: call()
    except ValueError: return True
    raise AssertionError('Expected guard rejection')


def main():
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30,) * 2); resource.setrlimit(resource.RLIMIT_CPU, (115, 115))
    sys.dont_write_bytecode = True; sys.pycache_prefix = str(H / (P + 'NEVER_CREATED_READER_V2_PYC')); tempfile.tempdir = '/tmp'
    outputs = {H / (P + suffix) for suffix in ('actual-reader-proof-v2.json', 'actual-reader-preparation-v2.json')}
    opened = {}; temporary = []; old_temporary = tempfile.TemporaryDirectory
    class DeclaredTemporary(old_temporary):
        def __enter__(self):
            name = super().__enter__(); temporary.append(Path(name).resolve()); return name
    tempfile.TemporaryDirectory = DeclaredTemporary
    def audit(event, args):
        if event == 'tempfile.mkdtemp': temporary.append(Path(os.fsdecode(args[0])).resolve())
        if event == 'import': assert args[0].split('.')[0] not in ('torch', 'triton', 'numpy', 'safetensors', 'transformers')
        if event in ('os.rename', 'os.remove', 'os.rmdir', 'os.mkdir'):
            for index, value in enumerate(args[:2] if event == 'os.rename' else args[:1]):
                if isinstance(value, (str, bytes)):
                    path = Path(os.fsdecode(value)); position = index+2 if event == 'os.rename' else 2 if event == 'os.mkdir' else 1
                    fd = args[position] if len(args) > position else None
                    if not path.is_absolute() and isinstance(fd, int) and fd >= 0: path = Path(os.readlink(f'/proc/self/fd/{fd}')) / path
                    path = path.resolve()
                    assert any(path == root or path.is_relative_to(root) for root in temporary), 'Reserved mutation forbidden'
        if event != 'open' or not isinstance(args[0], (str, bytes)): return
        path = Path(os.fsdecode(args[0])).resolve(); mode, flags = args[1:3]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            assert path in outputs or any(path.is_relative_to(root) for root in temporary), 'Reserved writes forbidden'; return
        if any(path.is_relative_to(root) for root in temporary) or not path.is_relative_to(ROOT) or not path.is_file(): return
        assert path.is_relative_to(H) and path.suffix in ('.py', '.json', '.md') and '/results/' not in str(path)
        assert not any(suffix in path.name for suffix in ('actual-source-closure', 'actual-runtime-closure', 'actual-finite-closure', 'actual-reader-failure'))
        opened[str(path)] = opened.get(str(path), 0) + path.stat().st_size; assert sum(opened.values()) <= 32*2**20
    sys.addaudithook(audit)
    wrapper = load(H / (P + 'actual-reader-v2.py'), 'source_only_cache_reader_V2')
    assert wrapper._v2_inverse == wrapper._v2_original
    reader, provider = wrapper.load(); composed = []; saved = reader.compile
    def capture(source, filename, *args, **kwargs):
        composed.append((filename, source)); return saved(source, filename, *args, **kwargs)
    reader.compile = capture
    runtime, helpers, _, controller, worker = reader.bind(); provider_bytes = reader._provider_bytes
    prior = json.loads((H / (P + 'actual-reader-preparation-v1.json')).read_bytes())
    assert prior['passed'] and all(prior['gates'].values())
    finite = next(s for f, s in composed if f.endswith(':whole_Adam6_finite_inverse'))
    assert hashlib.sha256(finite.encode()).hexdigest() == prior['reused_finite_source_sha256']
    assert reader.COST == prior['future_cost'] and worker.cache_counts(6) == prior['expected']['cache']
    assert wrapper.MLP_FORWARD_SHA == prior['MLP_forward_body']['sha256']
    assert wrapper.MLP_FORWARD_SHA in runtime.mlp.__code__.co_consts
    assert "initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']]" in next(s for f,s in composed if f.endswith(':whole_TP_runtime_inverse'))
    class SourceMeta:
        def read(self, path, expected=None):
            raw = path.read_bytes()
            if expected is not None: assert hashlib.sha256(raw).hexdigest() == expected['sha256']
            return json.loads(raw)
        def pinned(self, record): assert pin(Path(record['path'])) == record; return self.read(Path(record['path']))
    wrapper.prepared_workload(SourceMeta(), reader)
    assert pin(Path(wrapper.ROOT_HELPER['path'])) == wrapper.ROOT_HELPER
    names = {key: str(getattr(reader, key)) for key in ('ROOT_REVIEW', 'SOURCE', 'OUTPUT', 'FINITE_GATE', 'FINITE')}
    assert all(name.endswith('-v2.json') for name in names.values()) and reader.JOB_LABEL.endswith('_v4')
    reserved = [Path(name) for name in names.values()] + [H / (P + 'actual-reader-failure-v2.json')]
    for path in reserved:
        for mode, flags in (('x', os.O_CREAT | os.O_WRONLY), ('w', os.O_TRUNC | os.O_WRONLY), ('a', os.O_APPEND | os.O_WRONLY)):
            try: audit('open', (str(path), mode, flags))
            except AssertionError: pass
            else: raise AssertionError('Reserved write was permitted')
    contract = {key: True for key in ('GPU_AP', 'GPU_MF', 'GPU_source_admission', 'source_review_passed', 'root_authorized_after_C0', 'leases_released')}
    contract.update(cost=reader.COST, job_label=reader.JOB_LABEL, reader=pin(H / (P + 'actual-reader-v2.py')),
                    lease_provider=wrapper.LEASE, state_descriptor_provider=wrapper.STATE)
    class ContractMeta:
        calls = 0
        def pinned(self, record): self.calls += 1
    for key in contract:
        meta = ContractMeta(); rejects(lambda: wrapper.root_review_contract({k:v for k,v in contract.items() if k != key}, meta)); assert meta.calls == 0
    controls = H / (BW + 'actual-reader-proof-v7.py'); control = load(controls, 'frozen_entry_export_controls')
    namespace = {**vars(control), 'H': H, 'P': P}; source = controls.read_text()
    for name in ('failure_source', 'physical_entry', 'export_controls'):
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
        body = ast.get_source_segment(source, node).replace('-v7', '-v2').replace('backward_prefetch_original6_reader_failure_v7', 'gate_up_cache_original6_reader_failure_v2')
        body = body.replace(':whole_V6_reader_name_pin_inverse', ':whole_V1_cache_reader_pin_inverse')
        exec(compile(body, '<exact_source_control_name_inverse>', 'exec'), namespace)
    entry = namespace['physical_entry'](wrapper, reader, provider, contract)
    export = namespace['export_controls'](wrapper, reader, provider)
    argv = sys.argv; sys.argv = ['source_only_default_off']
    try:
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile((H / (P + 'actual-reader-v2.py')).read_bytes(), '<physical_cache_reader_default_off>', 'exec'),
                 dict(__name__='__main__', __file__=str(H / (P + 'actual-reader-v2.py'))))
        assert json.loads(stream.getvalue()) == dict(default_off=True, payload_bytes=0, GPU_calls=0)
    finally: sys.argv = argv
    paths = {key: H / (P + suffix) for key, suffix in
        (('GPU_AP', 'admitted-integration-v4.json'), ('GPU_MF', 'queue-manifest-integration-v4.json'),
         ('GPU_source_admission', 'root-actual-admission-v4.json'), ('root_source_review', 'root-source-review-v4.json'),
         ('independent_worker_review', 'independent-learner-review-v4-complete-provider-map-v1.json'))}
    refs = {key: pin(path) for key, path in paths.items()}
    actual_admission = json.loads(paths['GPU_source_admission'].read_bytes())
    worker_review = json.loads(paths['independent_worker_review'].read_bytes())
    assert actual_admission['passed'] and worker_review['source_review_passed']
    gates = dict(whole_frozen_reader_V1_pin_routing_inverse=True, new_V4_worker_controller_PREP_helper_refs=True,
        exact_unearned_Ready_workload_and_cache_prerequisites=True, canonical_rank_specific_TPv5_map=True,
        unchanged_MLP_forward_cache_counts_and_finite_source=True, complete11keys_before_provider_reads=True,
        physical_actual_main_isolated_before_all_actual_phases=True, sanitized_default_off_physical_argv=True,
        all_reserved_outputs_mutations_forbidden=True, exact_declared_temporary_export_controls=True,
        tiny_gate_absent_on_finite_validation_failure=True, tiny_gate_preserved_on_later_export_failure=True,
        actual_C0_leases_cost_and_root_readout_review_held=True)
    result = dict(schema='gate_up_base_cache_original6_actual_reader_source_preparation_v2', passed=True,
        utc=datetime.now(timezone.utc).isoformat(), source_only=True, default_off=True, dispatch_allowed=False,
        reader=pin(H / (P + 'actual-reader-v2.py')), proof=pin(Path(__file__)), guide=pin(H / (P + 'actual-reader-guide-v2.md')),
        frozen_predecessor=pin(wrapper.PREDECESSOR), reused_source_controls=pin(H / (P + 'actual-reader-preparation-v1.json')),
        root_admission_helper=wrapper.ROOT_HELPER, GPU_worker=pin(H / (P + 'worker-v4.py')),
        GPU_controller=pin(H / (P + 'controller-v4.py')), GPU_PREP=pin(H / (P + 'prepare-integration-v4.json')), **refs,
        future_actual_evidence_paths={key:str(path) for key,path in paths.items()}, future_root_review=names['ROOT_REVIEW'],
        future_output_paths=names, future_job_label=reader.JOB_LABEL, future_cost=reader.COST, gates=gates,
        physical_entry_control=entry, export_controls=export, expected=prior['expected'], MLP_forward_body=prior['MLP_forward_body'],
        reused_finite_source_sha256=prior['reused_finite_source_sha256'], composed_provider_bytes=provider_bytes,
        future_command=['taskset', '-c', '46', 'env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
            'OPENBLAS_NUM_THREADS=1', 'prlimit', '--as=4294967296', '--', 'timeout', '60', '/usr/bin/python3', '-B',
            str(H / (P + 'actual-reader-v2.py')), '--run', '--leases-released', '--root-review', names['ROOT_REVIEW']],
        source_metadata_pins={path:dict(bytes=Path(path).stat().st_size) for path in opened},
        resource_receipt=dict(CPU=44, CUDA_VISIBLE_DEVICES='', math_threads=1, RAM_limit_bytes=4<<30, wall_limit_seconds=120,
            source_metadata_read_bytes=sum(opened.values()), wall_seconds=time.monotonic()-started, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        actual_runtime_reads=0, actual_source_archive_reads=0, actual_model_payload_reads=0, actual_finite_passes=0, GPU_calls=0,
        qualification=prior['qualification'], scope='Focused successor controls reuse unchanged cache/tensor/runtime/finite evidence. Actual fresh C0/readout not executed.')
    body = (json.dumps(result, indent=2, allow_nan=False)+'\n').encode(); assert len(body) <= 32*2**10
    for path in outputs: assert not path.exists(); path.write_bytes(body)
    print(json.dumps(dict(passed=True, gates=len(gates), preparation=pin(H / (P + 'actual-reader-preparation-v2.json')), resource=result['resource_receipt'])))


if __name__ == '__main__': main()
