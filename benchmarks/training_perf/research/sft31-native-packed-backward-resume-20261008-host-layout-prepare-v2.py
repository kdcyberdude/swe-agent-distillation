"""Source-only held CPU subset screen and conditional full build packets."""
import ast
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
assert os.sched_getaffinity(0) == {44} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'))
signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU source preparation110s')))
signal.alarm(110)
began = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-native-packed-backward-resume-20261008-host-layout-'
cache_path, worker_path = (HERE / (PREFIX + n + '-v1.py') for n in ('cache', 'worker'))
spec = importlib.util.spec_from_file_location('CPU_source_only_layout_worker', worker_path)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
cache = worker.cache
for p in (cache_path, worker_path):
    ast.parse(p.read_text())
capture = io.StringIO()
with contextlib.redirect_stdout(capture):
    worker.main()
assert json.loads(capture.getvalue()) == {'status': 'DEFAULT_OFF', 'GPU_calls': 0, 'framework_imports': 0}
assert not any(name.startswith(('torch', 'numpy', 'triton', 'safetensors')) for name in sys.modules)
native = ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
assert cache.sha(native) == cache.NATIVE_SHA
model = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
items, digest = cache.header(model)
assert digest == '0392b8c3545a7c76e89e79aff4e82be9c4327a07ec21d40c66e5b5405eb2adcd'
checkpoint = {'path': str(model), 'stat': cache.stat(model), 'header_sha256': digest}
receipt_path = HERE / 'grpo31-current-BASE-model-full-hash-and-identity-resume-20261008-result-v1.json'
receipt_pin = {'path': str(receipt_path), 'sha256': '68c76bfd4686c0a979fd34627e64d85540825af94ae4e1dd426685b8f724dc1b'}
full_sha = cache.full_checkpoint_receipt(receipt_pin, checkpoint)
assert full_sha == '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
prior = cache.read(receipt_path)['prior_original_full_hash_receipt']
assert cache.sha(prior['path']) == prior['sha256']
geometry = {layer: cache.geometry(items, layer) for layer in range(60)}
assert sum(g['payload_bytes'] for rows in geometry.values() for g in rows) == 16535715840
assert sum(g['payload_bytes'] for l in (4, 5) for g in geometry[l]) == 575963136
assert geometry[5][0]['group_stems'][1] == geometry[5][0]['group_stems'][2]
source_paths = [Path(__file__).resolve(), HERE / (PREFIX + 'prepare-v1.py'), HERE / (PREFIX + 'prepare-failure-v1.json'), cache_path, worker_path, native, receipt_path, Path(prior['path']),
                HERE / 'sft31-native-packed-backward-resume-20261008-host-layout-source-audit-result-v1.json',
                HERE / 'sft31-native-packed-backward-resume-20261008-trace-components-result-v1.json']
sources = {str(p): cache.sha(p) for p in source_paths}
policy = {
    'schema': 'proposed_explicit_immutable_native_CPU_layout_model_data_contract_v1',
    'admission': 'Prospective contract; root source/policy admission of each CPU plan explicitly adopts these fields. This is not an exemption for unpinned data.',
    'derived_payloads_are_source_files': False,
    'source_archive_scope': 'Archive code, protected preparation/admission, original full-hash receipt, derivation receipt and immutable data manifest. Derived safetensors remain retained immutable model data referenced by that manifest, not copied as source files per job.',
    'original_identity': 'Same-boot earned original full23GB checksum/stat plus bounded current header; no duplicate full23GB scan absent changed identity. Screen layout scope remains8groups, full scope240.',
    'derived_identity': 'Every layer artifact path/size/stat/header/fullSHA and every q/scales payload dtype/shape/stride/full-byteSHA. Immutable readonly files, original checkpoint provenance, original native sourceSHA and producing admitted-planSHA.',
    'actual_validation': 'After build verify every native-to-file layout witness. Independently rehash every complete layer file with unchanged before/after stat before the timed CPU screen. A future training admission must retain a new shared parent validation receipt before measurements; no six-rank repeated full hash inside updates.',
    'live_access': 'Exact layer stat and original checkpoint stat at every cache access, tensor identity/version/shape/stride guard on reuse/release, one layer owner and actual no old mapping after each boundary; never force-unmap an outstanding alias.',
    'retention': 'Keep all immutable derived files, derivation manifest and result/failure with disk provenance. No overwrites or automatic regeneration. Future uses must bind both producer receipt and manifest SHA explicitly.',
    'caps_unchanged': 'Current training queue RSS sum remains208GiB and all GPU limits remain unchanged; physical shared pages do not waive RSS enforcement.',
    'arithmetic': 'Only original native CPU input-layout storage/lifetime changes; original native GPU repack/GEMM and BF16 dense VJP unchanged. No earlier numeric or quality failure waived.'}
proof_path = HERE / (PREFIX + 'source-proof-result-v1.json')
rss = int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:'))) * 1024
assert rss <= 128 * 1024**2
worker.write(proof_path, {'schema': 'native_CPU_layout_default_off_source_contract_proof_v1', 'status': 'PASS',
             'checks': ['Two ASTs compile', 'Actual DEFAULT_OFF parser imports no framework',
                        'Original native sourceSHA exact', 'Original group5 duplicate K-for-V geometry retained',
                        'Screen8groups575963136B/full240groups16535715840B',
                        'Earned full model hash receipt matches same current boot/stat/header without rehash'],
             'source_sha256': sources, 'original_checkpoint_sha256_reused': full_sha,
             'resources': {'CPU': 44, 'threads': 1, 'AS_bytes': 1024**3, 'actual_VmHWM_bytes': rss,
                           'seconds': time.monotonic() - began, 'GPU_calls': 0, 'framework_imports': 0},
             'actual_CPU_mapping_gate': False, 'actual_derived_data_built': False, 'automatic_promotion': False})
sources[str(proof_path)] = cache.sha(proof_path)
screen_label = 'sft31_native_CPU_layout_mapping_screen_resume_20261008_v1'
screen_result = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / screen_label / 'worker/result.json'
output = {}
for phase, layers, label, seconds, worker_seconds, disk_bytes in (
        ('screen', [4, 5], screen_label, 300, 270, 1024**3),
        ('full', list(range(60)), 'sft31_native_CPU_layout_full_build_resume_20261008_v1', 600, 570, 64 * 1024**3)):
    prep_path = HERE / (PREFIX + phase + '-preparation-v1.json')
    ap = HERE / (PREFIX + phase + '-admitted-plan-v1.json')
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label
    template = {'label': label, 'kind': 'cpu', 'gpus': [], 'cpu_threads': 4, 'worker_threads': 4,
                'max_ram_gib': 8, 'timeout_seconds': seconds, 'max_gpu_memory_mib': {},
                'command': [str(ROOT / 'benchmarks/.venv/bin/python'), str(worker_path), '--run', '--phase', phase,
                            '--plan', str(ap), '--output', '{output}'], 'source_sha256': {}, 'environment': {},
                'diagnostic_timing': True, 'default_off': True, 'dispatch_allowed': True,
                'decision': 'Verify exact original CPU layout bytes and one-layer mapping lifetime/performance before full build.' if phase == 'screen'
                else 'Only after actual promising subset gate: build240 exact native groups once as retained immutable model data.'}
    prep = {'schema': 'held_native_original_CPU_layout_' + phase + '_preparation_v1', 'default_off': True,
            'dispatch_allowed': False, 'phase': phase, 'native_source': str(native), 'layers': layers,
            'checkpoint_identity': checkpoint, 'checkpoint_full_identity_receipt': receipt_pin,
            'derived_directory': str(ROOT / 'benchmarks/results/training_perf/derived_native_CPU_layout' / (PREFIX + phase + '-v1')),
            'expected_result': str(job / 'worker/result.json'), 'expected_subset_result': str(screen_result),
            'subset_gate': None, 'source_sha256': sources, 'queue_template': template,
            'budget': {'CPU_threads': 4, 'math_threads': 4, 'host_RAM_bytes': 8 * 1024**3,
                       'AS_bytes': 16 * 1024**3, 'worker_seconds': worker_seconds,
                       'external_seconds': seconds, 'disk_bytes': disk_bytes},
            'external_monitor_required': 'Root hard-monitors actual whole CPU job group RSS<=8GiB throughout; retained launch/exit/timeout/RSS receipt. AS16GiB is a separate bounded virtual-address allowance for CPU Torch/runtime, not a physical RAM increase.',
            'CPU_affinity_source': 'Exact actual CPU queue launch cores; four inherited cores before framework import',
            'derived_data_policy': policy,
            'root_changes_allowed': {'default_off': [True, False], 'dispatch_allowed': [False, True],
                'root_source_admission': 'new root source/data-policy review path+SHA',
                'source_sha256': 'prep.sources+ownprep+rootreview; full additionally adds exact earned subset result path+SHA',
                'subset_gate': 'full only: exact expected_subset_result path+actual SHA after MERITED bytes/lifetime/performance gate'},
            'manifest_admission': {'default_off': [True, False], 'source_sha256': 'exact admitted plan.sources plus admitted plan path+SHA',
                                   'other_fields_unchanged': True},
            'verification': {'original_native_CPU_routine': True, 'full_byte_shape_stride_group_witnesses': 4 * len(layers),
                             'subset_alias_version_exception_and_ABBA': phase == 'screen',
                             'unchanged_native_GPU_arithmetic_references_reused': True, 'native_GPU_execution': False},
            'decision_limits': {'no_full_build_without_subset_gate': True, 'no_automatic_lifetime_or_RAM_raise': True,
                                'no_training_quality_or_hardware_ceiling_promotion': True,
                                'first_failure_stop_and_retain': True,
                                'contention': 'CPU/I/O diagnostic may coexist with root-owned large GRPO job. Record actual contention; this CPU screen does not establish full-recipe throughput or energy.'}}
    worker.write(prep_path, prep)
    worker.write(HERE / (PREFIX + phase + '-manifest-preparation-v1.json'),
                 {'schema': 'held_CPU_native_layout_manifest_v1', 'default_off': True, 'dispatch_allowed': False,
                  'preparation': {'path': str(prep_path), 'sha256': cache.sha(prep_path)},
                  'prospective_manifest': template, 'manifest_admission': prep['manifest_admission']})
    output[phase] = {'preparation': str(prep_path), 'sha256': cache.sha(prep_path),
                     'worker': str(worker_path), 'worker_sha256': cache.sha(worker_path),
                     'resources': prep['budget'], 'data_payload_bytes': sum(g['payload_bytes'] for l in layers for g in geometry[l])}
freeze = HERE / (PREFIX + 'source-freeze-v1.json')
worker.write(freeze, {'status': 'HELD', 'source_sha256': {str(p): cache.sha(p) for p in
             [cache_path, worker_path, Path(__file__).resolve(), proof_path,
              *[HERE / (PREFIX + phase + suffix) for phase in ('screen', 'full') for suffix in
                ('-preparation-v1.json', '-manifest-preparation-v1.json')]]},
             'no_GPU_or_heavy_CPU_build_calls': True, 'source_proof': {'path': str(proof_path), 'sha256': cache.sha(proof_path)}})
print(json.dumps({'status': 'HELD', 'packets': output, 'source_proof_sha256': cache.sha(proof_path),
                  'freeze_sha256': cache.sha(freeze), 'resources': {'actual_VmHWM_bytes': rss, 'seconds': time.monotonic() - began}}))
