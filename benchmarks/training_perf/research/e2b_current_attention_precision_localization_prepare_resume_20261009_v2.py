"""Small source/JSON-only head0 diagnostic preparation; never dispatches work."""
import ast
import copy
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / 'benchmarks/gpu_setup')]
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require, sha, read, write
from e2b_current_attention_precision_localization_resume_20261009_v1 import protected
from e2b_current_attention_vjp_prepare_resume_20261009_v2 import tiny_reference

STEM = 'e2b-current-attention-precision-localization-resume-20261009'
WORKER = HERE / 'e2b_current_attention_precision_localization_resume_20261009_v1.py'
PREP = HERE / (STEM + '-preparation-v2.json')
PROOF = HERE / (STEM + '-source-proof-v2.json')
MF = HERE / (STEM + '-manifest-preparation-v2.json')
GUIDE = HERE / (STEM + '-root-admission-guide-v2.json')
READER = HERE / 'e2b_current_attention_precision_localization_readout_resume_20261009_v1.py'


def ref(path):
    path = Path(path)
    require(path.stat().st_size <= 8 * 2**20, 'Only small source/JSON reads during controlled comparison')
    return dict(path=str(path), sha256=sha(path))


def main():
    started = time.monotonic()
    require(os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU45 and empty CUDA required')
    old_path = HERE / 'e2b-current-attention-vjp-resume-20261009-preparation-v2.json'
    old = read(old_path)
    gpu = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_current_attention_VJP_joined_resume_20261009_gpu1_v1'
    cpu = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_current_attention_VJP_joined_independent_CPU_resume_20261009_v1'
    result_path, audit_path = gpu / 'worker/current-full-VJP-result.json', cpu / 'worker/current-full-VJP-independent-result.json'
    prior, audit = read(result_path), read(audit_path)
    require(prior['completed'] and prior['identity_join_pass'] and prior['first_candidate_strict_failure_head'] == 0
            and audit['status'] == 'CURRENT_JOINED_FULL_F64_VJP_STRICT_FAILURE_RETAINED'
            and prior['numerical_policy'] == audit['policy'] == old['numerical_policy'], 'Earned head0 joined strict failure required')
    references = {name: dict(value['reference']) for name, value in prior['cases'][0]['metrics'].items()}
    require(set(references) == {'Y', 'gQ', 'per_head_gK', 'per_head_gV'}, 'All four reusable full VJP references required')
    outputs = {name: next(row for row in prior['retained_arrays'] if row['role'] == 'native-' + name + '-BF16') for name in references}
    inputs = [old['current_fixture'], *old['retained_payloads'].values(), old['QK_references'][0],
              next(row for row in old['QK_outputs'] if row['role'] == 'native'), *references.values(), *outputs.values()]
    require(all(Path(link['path']).stat().st_size == link['bytes'] for link in inputs), 'Retained metadata/file extent changed')
    recorded_path = HERE / 'e2b_global_triangular_qk_current_all8_preparation_resume_20261008_v1.json'
    recorded = read(recorded_path)['fixture']['header']
    require(recorded['query']['shape'] == [1, 8, 7437, 512] and recorded['shared_key']['shape'] == [7437, 512]
            and recorded['mask']['shape'] == [1, 1, 7437, 7437], 'Recorded represented input layout differs')
    ast.parse(READER.read_text())
    text = WORKER.read_text()
    tree = ast.parse(text)
    require('torch.float64' not in text and '.double()' not in text
            and not any(isinstance(node, ast.Name) and node.id == 'triangular_qk' for node in ast.walk(tree)),
            'Diagnostic must not create FP64 or replacement QK GEMMs')
    require(text.index("protected(read(plan['preparation']), plan)") < text.index("for link in plan['input_files']:")
            < text.index('inherited_leases((1,))') < text.index('import torch as torch_module'), 'Admission must precede data/lease/framework work')
    equations = ['ds = probability * (dp - (dp * probability).sum(-1, keepdim=True))',
                 'return dict(gQ=mm(ds, k32), per_head_gK=mm(ds.T, q32))', 'dp32 = mm(go32, v32.T)',
                 'score32.masked_fill_(col > row, -torch.inf)', "result['new_FP32_GEMMs'] == 15",
                 "for (owner, key), value in zip(flags, previous):"]
    require(all(text.count(equation) == 1 for equation in equations), 'Fixed equation/budget/restoration seam differs')
    finite_difference = tiny_reference()
    resource_caps = dict(physical_GPU=1, CPU=1, math=1, RAM_GiB=12, GPU_MiB=8192,
                         worker_seconds=270, queue_seconds=300, retained_MiB=512,
                         new_FP64_GEMMs=0, new_FP32_GEMMs=15, new_BF16_GEMMs=1,
                         later_independent_reader_CPU=1, later_independent_reader_RAM_GiB=2, later_independent_reader_seconds=150)
    prep = dict(schema='e2b_current_head0_precision_localization_v1', default_off=True, dispatch_allowed=False,
                hold_reason='Retained fallback only: prioritize low-precision production; needs a concrete BF16/FP8 decision, fullsix closure and explicit root source/lease admission. No FP32-heavy run is currently authorized.',
                preparation=str(PREP), worker=str(WORKER), worker_sha256=sha(WORKER), UUID=old['UUID'], tokens=7437, head=0,
                current_fixture=old['current_fixture'], forward_AV=old['retained_payloads']['forward_AV'],
                backward_dQ=old['retained_payloads']['backward_dQ'], incoming_AV=old['retained_payloads']['incoming_AV'],
                QK_reference=old['QK_references'][0], native_scores=next(row for row in old['QK_outputs'] if row['role'] == 'native'),
                full_references=references, native_outputs=outputs, input_files=inputs,
                native_library=old['native_library'], forward_library=old['forward_library'],
                vendor_versions=old['vendor_versions'], Torch_git=old['Torch_git'], numerical_policy=old['numerical_policy'],
                earned_evidence=dict(full_VJP_result=ref(result_path), independent_readout=ref(audit_path),
                                     original_preparation=ref(old_path), original_GPU_receipt=ref(gpu / 'receipt.json'),
                                     original_CPU_receipt=ref(cpu / 'receipt.json'), current_all8_audit=old['current_all8_audit'],
                                     retained_AV_dQ_audit=old['retained_AV_dQ_audit']),
                resource=resource_caps, source_sha256={}, automatic_promotion=False,
                production_precision_scope='No production FP64 or similar path; existing FP64 references are reused validation evidence only. This diagnostic is held behind the low-precision production work.',
                decision='Localize first head0 strict failure using retained same-input FP64 QK plus all four full VJP output references. Fixed FP32 ablations remove score/P/dP/dScore storage rounding separately; native P16 and dScore16 replay joins must pass first. Zero new FP64 GEMMs and zero training/model loads.',
                gate_interpretation='Unchanged strict coordinate/row gates assess diagnostic BF16 outputs only. Native failures never waive gates; no candidate numerical or quality qualification. One-head layout differs from all8 original BMM and shared-head sum is unmeasured.',
                runtime_header_and_payload_verification='Deferred to root-approved worker; no binary fixture headers or payloads read by this preparation.')
    positive = copy.deepcopy(prep)
    positive.update(default_off=False, dispatch_allowed=True, hold_reason=None,
                    root_source_admission=dict(path='/tmp/root-localization-review.json', sha256='1' * 64),
                    source_sha256={'/tmp/root-localization-review.json': '1' * 64})
    protected(prep, positive)
    rejected = []
    for field in ['default_off', 'dispatch_allowed', 'hold_reason', 'tokens', 'head', 'numerical_policy', 'resource', 'QK_reference', 'root_source_admission', 'source_sha256']:
        bad = copy.deepcopy(positive)
        bad[field] = False if field == 'dispatch_allowed' else True if field == 'default_off' else 'mutated'
        try:
            protected(prep, bad)
        except (ValueError, TypeError, AttributeError):
            rejected.append(field)
        else:
            raise ValueError('Mutation admitted: ' + field)
    default = subprocess.run(['/usr/bin/python3', str(WORKER)], capture_output=True, text=True, timeout=10, check=True)
    require(json.loads(default.stdout) == {'dispatch_allowed': False, 'GPU_framework_calls': 0}, 'Actual default-off CLI differs')
    proof = dict(status='SOURCE_ONLY_HEAD0_LOCALIZATION_READY_PENDING_ROOT_ADMISSION', created_utc=datetime.now(timezone.utc).isoformat(),
                 zero_framework_calls=True, binary_fixture_reads=0, binary_fixture_hashes=0, source_files_maximum_bytes=8 * 2**20,
                 same_input_references_reused=list(references), metadata_bytes_checked=True, runtime_replay_joins_required=['shared_K', 'native_P16', 'native_dScore16'],
                 unchanged_policy=old['numerical_policy'], source_equations_checked=equations, admission_mutations_rejected=rejected,
                 actual_default_off_stdout=json.loads(default.stdout), analytic_causal_VJP_finite_difference=finite_difference,
                 recorded_tensor_headers_verified_without_binary_reads=True,
                 original_strict_failures_retained=True, no_quality_or_performance_claim=True, prospective_cost=resource_caps,
                 CPU=dict(affinity=[45], seconds=time.monotonic() - started, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))
    write(PROOF, proof)
    source_paths = [WORKER, READER, Path(__file__).resolve(), PROOF, old_path, result_path, audit_path, recorded_path, gpu / 'receipt.json', cpu / 'receipt.json',
                    Path(old['current_all8_audit']['path']), Path(old['retained_AV_dQ_audit']['path']),
                    HERE / 'e2b_global_triangular_qk_operation_resume_20261008_v2.py',
                    HERE / 'e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1.py',
                    HERE / 'e2b_global_triangular_qk_numerics_resume_20261008_v1.py',
                    HERE / 'e2b_query_tiled_attention_readout_resume_20261008.py',
                    HERE / 'e2b_gelu_product_backward_readout_resume_20261008.py', HERE / 'sft31_attention_tail_audit_v1.py',
                    HERE / 'e2b_actor_density_v1.py', HERE / 'e2b_owner_snapshot_v2.py', HERE.parent / 'gpu_queue.py',
                    ROOT / 'benchmarks/gpu_setup/run.py', Path(old['native_library']['path']), Path(old['forward_library']['path'])]
    prep['source_sha256'] = {link['path']: link['sha256'] for link in map(ref, source_paths)}
    write(PREP, prep)
    manifest = dict(label='e2b_current_attention_head0_precision_localization_resume_20261009_gpu1_v1', kind='diagnostic', gpus=[1],
                    cpu_threads=1, worker_threads=1, max_ram_gib=12, timeout_seconds=300, max_gpu_memory_mib={'1': 8192},
                    environment={}, diagnostic_timing=True, default_off=True, dispatch_allowed=False, hold_reason=prep['hold_reason'],
                    automatic_promotion=False, decision=prep['decision'],
                    command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(WORKER), '--run', '--plan',
                             str(HERE / (STEM + '-admitted-plan-v2.json')), '--output', '{output}'],
                    source_sha256={**prep['source_sha256'], str(PREP): sha(PREP)})
    spec = importlib.util.spec_from_file_location('_head0_localization_queue_validate', HERE.parent / 'gpu_queue.py')
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    queue.validate(manifest, verify_sources=True)
    write(MF, manifest)
    cpu_manifest = dict(label='e2b_current_attention_head0_precision_localization_independent_CPU_resume_20261009_v1',
                        kind='cpu', gpus=[], cpu_threads=1, worker_threads=1, max_ram_gib=2, timeout_seconds=180,
                        max_gpu_memory_mib={}, environment={}, diagnostic_timing=True, default_off=True, dispatch_allowed=False,
                        hold_reason='Fallback GPU diagnostic is not admitted; actual completed receipt and root CPU admission are required.',
                        automatic_promotion=False, decision='Independently reproduce all fourteen same-reference FP32/BF16 ablation output metrics using unchanged gates; zero GPU calls or new reference GEMMs.',
                        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(READER), '--run', '--job',
                                 str(ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']), '--plan',
                                 manifest['command'][4], '--output', '{output}'], source_sha256=manifest['source_sha256'])
    queue.validate(cpu_manifest, verify_sources=True)
    cpu_mf_path = HERE / (STEM + '-CPU-manifest-preparation-v2.json')
    write(cpu_mf_path, cpu_manifest)
    require(not any(name in sys.modules for name in ('numpy', 'torch', 'triton', 'safetensors')), 'Source proof imported numerical/GPU framework')
    write(GUIDE, dict(status='PREPARED_DEFAULT_OFF_ROOT_REVIEW_REQUIRED', preparation=ref(PREP), manifest=ref(MF), proof=ref(PROOF), worker=ref(WORKER),
                     CPU_manifest=ref(cpu_mf_path), reader=ref(READER),
                     resource=resource_caps, source_pins=len(prep['source_sha256']),
                     root_admission=['Held fallback only. Dispatch requires root to identify a concrete BF16/FP8 production decision that cheaper retained evidence cannot resolve. No current FP32-heavy run authorization.',
                                     'Wait for controlled all6 comparison closure; check actual process/leases and disk.',
                                     'Review/verify all small source pins plus all original input/reference binary hashes after closure.',
                                     'Create a fresh pinned root review; copy held preparation unchanged except default_off=false, dispatch_allowed=true, hold_reason=null and source_sha256 extended only by root review.',
                                     'Copy held manifest with default_off=false, dispatch_allowed=true, hold_reason=null; source closure equals admitted plan sources plus its own SHA256. Validate before enqueue.',
                                     'Root may enqueue only the admitted manifest. Preparation starts no queue/services and takes no GPU leases.',
                                     'After closure bind a bounded independent CPU readout of retained outputs against existing references; until then diagnostic status remains unqualified.'],
                     decision=prep['decision'], missing_evidence=['Runtime same-head P16/dScore16 joins; actual safetensors and NPY header/layout checks.',
                                                                  'All-head/shared-head numerical accuracy; complete SFT quality/performance; no result yet.'],
                     input_hash_validation_performed=False, automatic_promotion=False,
                     production_precision_scope=prep['production_precision_scope'],
                     BF16_decision_resolved='Separate score16, P16, dP16 and dScore16 storage errors before choosing which accumulators/intermediates a BF16/FP8 kernel must keep in FP32. This is accuracy localization, not a speed candidate.'))
    print(json.dumps(dict(preparation=ref(PREP), manifest=ref(MF), proof=ref(PROOF), guide=ref(GUIDE), CPU_seconds=time.monotonic() - started)))


if __name__ == '__main__':
    main()
