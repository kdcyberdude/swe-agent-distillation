"""Default-off fresh original-six cache source/runtime/one-pass finite reader."""
import ast
import builtins
import hashlib
from pathlib import Path
import sys
from types import ModuleType

H = Path(__file__).resolve().parent
PREFIX = 'sft31-current-gate-up-base-cache-resume-20261010-'
READY = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
BASE = H / 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-actual-reader-v6.py'
BASE_SHA = 'ca036d345071ebdb6ab12bc045d7cb7f4a842ccc53703f6575266c5a1abd8c45'
WORKER_SHA = '47d104223ed51260ca131d851c5646fd21abc343649f97aa304fc6cac5236f68'
CONTROLLER_SHA = '79966eb61464d514cf50bd3810ea1343b62d5420ee369c8688631450cfbe3881'
PREP_SHA = '0414b7374d610d6c08de5434261601cb8d07656d5a178a90d69cac336955bddf'
ROOT_HELPER = dict(path=str(H / (PREFIX + 'root-admit-v2.py')), bytes=4995,
    sha256='2ed3397b3bde832ba3a5c3301ac7986647f98e2b7deb3b6584c261e5a9067497')
MLP_FORWARD_SHA = 'be6c489cfb8aeb3c1452154a17e0c2f1be9307aa2db19833c983060606dab243'
_raw = BASE.read_bytes()
if hashlib.sha256(_raw).hexdigest() != BASE_SHA:
    raise ValueError('Frozen canonical original-six reader machinery')
_base = ModuleType('private_original6_cache_reader_machinery')
_base.__file__ = str(BASE)
exec(compile(_raw, str(BASE), 'exec'), vars(_base))
change, require, LEASE, STATE = _base.change, _base.require, _base.LEASE, _base.STATE
root_review_contract = _base.root_review_contract


def prepared_workload(meta, reader):
    prior = meta.read(H / (READY + 'prepare-integration-v4.json'),
        {'sha256': '45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320'})
    current = meta.read(H / (PREFIX + 'prepare-integration-v2.json'), {'sha256': PREP_SHA})
    added = {'gate_up_base_cache', 'gate_up_cache_prerequisites', 'expected_cache_counts'}
    permitted = {'schema', 'prepared_utc', 'job_label', 'source_check', 'source_preparation_verification',
        'source_sha256', 'root_binding', 'held_commands', 'future_queue_schema', 'declared_earned_field_changes'}
    require(set(current) == set(prior) | added and all(current[key] == value for key, value in prior.items()
        if key not in permitted), 'Every unearned Ready math/corpus/objective/checkpoint/optimizer/cap field exact')
    require(current['gate_up_base_cache'] == dict(root_admitted=False, source_review_passed=False,
        layers=list(range(60)), roles=['gate_proj', 'up_proj'], cap_bytes_per_rank=11333468160,
        represented_input_equality=True, original_native_input_VJP=True, grouped_cached_pair_witness=True)
        and set(current['declared_earned_field_changes']) == set(prior['declared_earned_field_changes']) | added
        and current['expected_cache_counts'] == reader.cache_counts(6), 'Only three exact earned cache fields')
    refs = current['gate_up_cache_prerequisites']
    require(set(refs) == {'V1_component_source_proof', 'V2_ready_component_source_proof',
        'V2_component_independent_review', 'Ready_V4_source_proof', 'Ready_V4_independent_review'}, 'Five frozen cache prerequisites')
    require(refs == reader.cache_prerequisites, 'Exact worker-reviewed cache prerequisites')
    for name, ref in refs.items():
        evidence = meta.pinned(ref)
        require(evidence['source_review_passed' if name.endswith('independent_review') else 'passed'],
            'Frozen cache prerequisite passed: ' + name)


def cache_source(source):
    seams = [
        ('sft31_current_P2P_fused_pack_integration_ready_fix_resume_20261010_v4',
         'sft31_current_gate_up_base_cache_integration_resume_20261010_v2'),
        ("TP + 'runtime-reader-v4.py': '362fb5fdba6074ad6e91e2a3f795f28198311b21a2c57a2a3fab5dc25310dbe9'",
         "TP + 'runtime-reader-v5.py': 'cad06fa5a794eece013851ed2bbaa080b34f7b4267c359cdee45ce8089883a58'"),
        ("original = pinned_source(TP + 'runtime-reader-v4.py')", "original = pinned_source(TP + 'runtime-reader-v5.py')"),
        ("runtime.__file__ = str(H / (TP + 'runtime-reader-v4.py'))", "runtime.__file__ = str(H / (TP + 'runtime-reader-v5.py'))"),
        ('    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)',
         '    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)\n    _root_review_contract(review, meta)'),
        ('    meta.pinned(helper)', "    require(helper == _root_helper, 'Exact reviewed CPU admission-helper bytes/SHA')\n    meta.pinned(helper)"),
        ("    require(root_source['source_review_passed'] and root_source['all_qualification_held'], 'Actual root source review')",
         "    require(root_source['source_review_passed'] and root_source['all_qualification_held'], 'Actual root source review')\n    require(root_source['gate_up_cache_prerequisites'] == plan['gate_up_cache_prerequisites'] == plan['root_source_admission']['gate_up_cache_prerequisites'], 'Exact root source review/AP cache prerequisites')"),
        ("        'sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py'):",
         "        'sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py',\n        PREFIX + 'binding-v2.py', PREFIX + 'candidate-v1.py'):"),
        ("    worker = types.SimpleNamespace(CAP=CAP, counts=training_counts, require=require)",
         "    worker = types.SimpleNamespace(CAP=CAP, counts=training_counts, cache_counts=count_provider.cache_counts, require=require)\n    globals()['cache_counts'] = count_provider.cache_counts\n    globals()['cache_prerequisites'] = count_provider._cache_refs"),
        ('    def read(self, path, expected=None):\n        result = original_read',
         '    def read(self, path, expected=None):\n        if str(Path(path).resolve()) not in self.values:\n            size = Path(path).stat().st_size\n            require(self.bytes + size + _provider_bytes <= COST["metadata_source_bytes"], "Metadata/provider budget before read")\n            require(self.bytes + size + _provider_bytes + getattr(self, "source_bytes", 0) <= COST["source_meta_bytes"], "Source/metadata/provider budget before read")\n        result = original_read'),
    ]
    for line in source.splitlines():
        if 'worker-v4.py' in line or 'controller-v4.py' in line:
            seams.append((line, line.replace('worker-v4.py', 'worker-v2.py').replace('controller-v4.py', 'controller-v2.py')))
    for name in ('ROOT_REVIEW', 'SOURCE', 'OUTPUT', 'FINITE_GATE', 'FINITE'):
        line = next(line for line in source.splitlines() if line.startswith(name + ' = H / (PREFIX +'))
        seams.append((line, line.replace('-v4.json', '-v1.json')))
    seams += [('root-admit-v4.py', 'root-admit-v2.py'), ('prepare-{mode}-v4.json', 'prepare-{mode}-v2.json')]
    return change(source, seams)


def load():
    _base.PREFIX, _base.WORKER_SHA, _base.CONTROLLER_SHA = PREFIX, WORKER_SHA, CONTROLLER_SHA
    _base.ROOT_HELPER, _base.__file__ = ROOT_HELPER, __file__
    _base.backward_source, _base.prepared_workload = cache_source, prepared_workload
    reader, provider = _base.load()
    reader._provider_bytes += len(_raw) + Path(__file__).stat().st_size
    original_compile = reader.compile
    def compose(source, filename, *args, **kwargs):
        if filename.endswith(':whole_TP_runtime_inverse'):
            source = change(source, [
                ('a7e6f4181d9c93cbf53c764df3b2edbde0b5627cf305d56db9fc304d3d3a79d9', MLP_FORWARD_SHA),
                ("'centered_attention','fused_attention','two_buffer_prefetch')", "'centered_attention','fused_attention','two_buffer_prefetch','gate_up_base_cache')"),
                ("       'Actual protected continuous AP')", "       'Actual protected continuous AP')\n    require(plan['gate_up_base_cache'] == {**prep['gate_up_base_cache'], 'root_admitted': True, 'source_review_passed': True}, 'Exact earned cache opt-in; all other fields unchanged')")])
        return original_compile(source, filename, *args, **kwargs)
    reader.compile = compose
    original_close = reader.close
    def close(runtime, helpers, source_close, controller, worker, meta, review):
        result = original_close(runtime, helpers, source_close, controller, worker, meta, review)
        all6 = []
        for rank in range(6):
            raw = meta.read(reader.ACTIVE / f'raw-resident-route-rank{rank}.json')
            cache = raw['stats']['layer_protocol']['gate_up_base_cache']
            grouped = meta.read(reader.ACTIVE / f'GPU-accum-update1-grouped-binding-rank{rank}.json')['stats']['reuse']
            require(not cache['fit_qualified'] and not cache['performance_qualified']
                and 0 < cache['input_peak_bytes'] <= 1259274240
                and cache['input_peak_bytes'] <= cache['peak_bytes'] <= 11333468160, 'Exact bounded cache input/output retention; qualification held')
            all6.append(dict(rank=rank, cache=cache, grouped_cache_witnesses={key: grouped[key] for key in
                ('cached_pairs', 'cached_equal_checks', 'native_logical_slices_avoided', 'logical_slice_calls', 'full_group_GEMMs', 'sibling_hits')}))
        result.update(schema='gate_up_base_cache_original6_runtime_source_closure_v1',
            gate_up_cache_all6=all6, gate_up_cache_counts=worker.cache_counts(6),
            cache_runtime_scope='Exact emitted equality/count/retention/restoration metadata; terminal joins are source-pinned with original counters, without new per-edge chronology.')
        return result
    reader.close = close
    return reader, provider


def main():
    if '--run' not in sys.argv:
        print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}')
        return
    reader, provider = load()
    node = next(n for n in ast.parse(provider._scope_source).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    source = change(ast.get_source_segment(provider._scope_source, node), [
        ('actual-finite-gate-v4.json', 'actual-finite-gate-v1.json'),
        ('ready_fixed_original6_reader_failure_v4', 'gate_up_cache_original6_reader_failure_v1')])
    namespace = {**vars(provider), 'load': lambda: reader, 'FAILURE': H / (PREFIX + 'actual-reader-failure-v1.json')}
    exec(compile(source, __file__ + ':whole_retained_failure_wrapper_inverse', 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
