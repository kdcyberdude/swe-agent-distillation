"""CPU45 source/header-only preparation; no payloads, frameworks or dispatch."""
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

from e2b_grpo_query_tile_capacity_resume_20261009_v1 import (
    HERE, ROOT, POLICY, RESOURCE, UUID, protected, read, require, sha, write,
)

STEM = 'e2b_grpo_query_tile_capacity_resume_20261009'
WORKER = HERE / (STEM + '_v1.py')
KERNEL = HERE / (STEM + '_kernel_v1.py')
READER = HERE / (STEM + '_readout_v1.py')
PREP = HERE / (STEM + '_preparation_v1.json')
PROOF = HERE / (STEM + '_source_proof_v1.json')
MF = HERE / (STEM + '_manifest_preparation_v1.json')


def small_link(path):
    path = Path(path)
    require(path.suffix in ('.py', '.json') and path.stat().st_size <= 8 * 2**20, 'Small source/metadata only')
    return dict(path=str(path), sha256=sha(path))


def header(link):
    path = Path(link['path'])
    require(path.stat().st_size == link['bytes'], 'Retained file extent changed')
    with path.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        require(0 < size <= 65536, 'Bounded safetensors header required')
        raw = stream.read(size)
    meta = json.loads(raw)
    for key, value in meta.items():
        if key == '__metadata__':
            continue
        begin, end = value['data_offsets']
        require(0 <= begin <= end <= link['bytes'] - 8 - size, 'Retained tensor extent outside file')
    return dict(bytes_read=8 + size, header_sha256=hashlib.sha256(raw).hexdigest(), tensors=meta)


def reference_header(link):
    path = Path(link['path'])
    require(path.stat().st_size == link['bytes'], 'Retained reference extent changed')
    with path.open('rb') as stream:
        magic, version = stream.read(6), stream.read(2)
        require(magic == b'\x93NUMPY' and version in (b'\x01\x00', b'\x02\x00'), 'Recorded NPY layout required')
        size = int.from_bytes(stream.read(2 if version == b'\x01\x00' else 4), 'little')
        require(0 < size <= 4096, 'Bounded retained reference header required')
        raw = stream.read(size)
        offset = stream.tell()
    metadata = ast.literal_eval(raw.decode('ascii').strip())
    require(metadata == dict(descr='<f8', fortran_order=False, shape=(7437, 512))
            and offset + 7437 * 512 * 8 == link['bytes'], 'Same represented full head0 reference shape/dtype required')
    return dict(bytes_read=offset, header_sha256=hashlib.sha256(raw).hexdigest(), metadata=metadata)


def main():
    started = time.monotonic()
    require(os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'CPU45/math1/empty CUDA required')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Source preparation180s')))
    signal.setitimer(signal.ITIMER_REAL, 180)
    old_path = HERE / 'e2b-current-attention-precision-localization-resume-20261009-preparation-v2.json'
    old = read(old_path)
    rank_path = HERE / 'e2b-small-grpo-current-learner-capacity-source-rank-resume-20261009-v1.json'
    require(sha(rank_path) == '32928fdc029db91f8a9618b4d32a124ba66ecbc19e6bbda296996172411dc1a4', 'Exact current capacity ranking required')
    prior = read(old['earned_evidence']['full_VJP_result']['path'])
    audit = read(old['earned_evidence']['independent_readout']['path'])
    require(prior['completed'] and prior['identity_join_pass'] and prior['first_candidate_strict_failure_head'] == 0
            and audit['status'] == 'CURRENT_JOINED_FULL_F64_VJP_STRICT_FAILURE_RETAINED'
            and prior['numerical_policy'] == audit['policy'] == old['numerical_policy'] == POLICY,
            'Existing same-input joined full VJP references required; failures remain retained')
    references = old['full_references']
    require(set(references) == {'Y', 'gQ', 'per_head_gK', 'per_head_gV'}
            and references == {name: value['reference'] for name, value in prior['cases'][0]['metrics'].items()},
            'Four exact retained head0 reference bindings required')
    inputs = {key: old[key] for key in ('current_fixture', 'forward_AV', 'backward_dQ', 'incoming_AV')}
    headers = {key: header(link) for key, link in inputs.items()}
    expected = dict(current_fixture={'query': [1, 8, 7437, 512], 'shared_key': [7437, 512], 'mask': [1, 1, 7437, 7437]},
                    forward_AV={'B': [7437, 512]}, backward_dQ={'B': [7437, 512]}, incoming_AV={'gY': [8, 7437, 512]})
    for role, entries in expected.items():
        for key, shape in entries.items():
            require(headers[role]['tensors'][key]['shape'] == shape and headers[role]['tensors'][key]['dtype'] == 'BF16',
                    'Genuine retained represented operand header differs')
    reference_headers = {name: reference_header(link) for name, link in references.items()}
    original_kernel = HERE / 'e2b_query_tiled_attention_resume_20261008.py'
    original, candidate = original_kernel.read_text(), KERNEL.read_text()
    seams = [('QUERY_TILE = 512', 'QUERY_TILE = 128'),
             ('query.shape[:2] != (1, 8)', 'query.shape[:2] not in ((1, 1), (1, 8))'),
             ('module.num_key_value_groups != 8', 'module.num_key_value_groups != query.shape[1]'),
             ('Original B1/GQA8/full-key/BF16/D256-or512 geometry required', 'Original B1/shared-KV/full-key/BF16/D256-or512 geometry required')]
    transformed = original
    for before, after in seams:
        require(transformed.count(before) == 1, 'Unique inherited query-tile seam required')
        transformed = transformed.replace(before, after)
    require(transformed == candidate, 'Candidate must equal existing query tile source with only four declared seams')
    for before, after in reversed(seams):
        transformed = transformed.replace(after, before)
    require(transformed == original, 'Full inherited source inverse differs')
    tree = ast.parse(candidate)
    forward = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'attention_forward')
    loop = next(node for node in forward.body if isinstance(node, ast.For))
    require(candidate.index('query32 = query.float()') < candidate.index('for start in range')
            and 'key.float()' not in ast.unparse(loop) and 'value.float()' not in ast.unparse(loop)
            and 'attention_mask[:, :, start:stop, :]' in candidate and 'keys32.transpose(2, 3)' in candidate
            and 'softmax(scores, dim=-1, dtype=torch.float32)' in candidate
            and 'values32).to(output_dtype)' in candidate and 'use_reentrant=False' in candidate,
            'Original full-key additive-mask FP32 equations and FP32-before-BF16 shared gradient path required')
    source = WORKER.read_text()
    for path in (WORKER, KERNEL, READER):
        ast.parse(path.read_text())
    require('torch.float64' not in source + candidate and '.double()' not in source + candidate,
            'No new FP64 attention/reference computation permitted')
    require(source.index("protected(read(plan['preparation']), plan)") < source.index("for link in plan['input_files']:")
            < source.index('inherited_leases((0,))') < source.index('import torch as torch_module')
            and source.index("result['one_head_numerical_screen_pass'] =") < source.index("if result['one_head_numerical_screen_pass']:")
            < source.index('began = time.perf_counter()'), 'Admission, retained joins and fixed numerical gates must precede timing')
    native_path = HERE / 'e2b_attention_candidate_v2_integration.py'
    require(sha(native_path) == '23624be77f1243cb3bd347406f6193a875e7b215351cfd2837c80510fc185010', 'Current selected native FP32 attention changed')
    gemma = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py'
    require('hidden_states, _ = self.self_attn(' in gemma.read_text(), 'Current decoder discards attention weights')
    native_source = native_path.read_text()
    require(all(equation in native_source for equation in ('repeat_kv(key.float(), module.num_key_value_groups)',
            'repeat_kv(value.float(), module.num_key_value_groups)', 'query.float(), keys.transpose(2,3)',
            'scores + attention_mask.float()', 'softmax(scores,dim=-1,dtype=torch.float32)',
            'torch.matmul(probabilities, values).to(query.dtype)')), 'Current baseline arithmetic equations required')
    tails = []
    for tokens in (1, 127, 128, 129, 7437, 15988, 32768):
        intervals = [(start, min(start + 128, tokens)) for start in range(0, tokens, 128)]
        require(intervals[0][0] == 0 and intervals[-1][1] == tokens and sum(stop - start for start, stop in intervals) == tokens
                and all(intervals[index][1] == intervals[index + 1][0] for index in range(len(intervals) - 1)), 'Query rows must cover the original sequence exactly')
        tails.append(dict(tokens=tokens, tiles=len(intervals), final_rows=intervals[-1][1] - intervals[-1][0], full_key_rows=tokens))
    prep = dict(schema='e2b_current_FP32_retained_one_head_query128_preparation_v1', default_off=True, dispatch_allowed=False,
                hold_reason='Explicit root source/lease admission and a quiet disjoint GPU0 screen required; all-head and long-context capacity remain unqualified.',
                preparation=str(PREP), worker=str(WORKER), worker_sha256=sha(WORKER), kernel=str(KERNEL), kernel_sha256=sha(KERNEL),
                physical_GPU=0, UUID=UUID, tokens=7437, head=0, query_tile=128, numerical_policy=POLICY,
                resource=RESOURCE, inputs=inputs, input_files=[*inputs.values(), *references.values()], full_references=references,
                vendor_versions=old['vendor_versions'], Torch_git=old['Torch_git'], earned_evidence=old['earned_evidence'],
                represented_scope='Genuine retained rank1 layer4 SFT Q/shared-K/shared-V and incoming AV gradient; all7437 query/key positions and actual additive mask. One head0 contiguous replay; no GRPO learner fixture or all-head sum qualification.',
                current_baseline='Selected nativev5 attentioncandidatev2: BF16 represented operands/body, TF32-off FP32 score/softmax/AV, FP32 shared-KV reduction before one BF16 leaf cast.',
                reference_scope='Four existing full ideal attention FW/VJP head0 references on identical represented BF16 inputs/incoming; reuse only, zero new FP64 GEMMs.',
                numerical_policy_justification='Reuse the prior frozen 1.5BF16-ULP +1e-6 full-reference RMS coordinate allowance, each-row0.0045 relative RMSE and exact-zero-row0 budget. Check current native and candidate independently against the same four retained references; report distributions and outliers. Hash differences are diagnostics, not rejection.',
                decision='First decide whether query128 recompute is numerically viable and reduces retained one-head full FW/VJP peak memory. Only if both baseline and candidate pass frozen gates, measure2warmups and3interleaved complete one-head FW/VJP timings. No complete-cycle gain or long-T capacity promotion.',
                immutable_learner_guard=8192, objective_changed=False, full_masks_preserved=True, new_FP64_GEMMs=0,
                all_head_shared_KV_qualified=False, long_context_capacity_qualified=False, GRPO_speedup=None,
                automatic_promotion=False, source_sha256={})
    positive = copy.deepcopy(prep)
    positive.update(default_off=False, dispatch_allowed=True, hold_reason=None,
                    root_source_admission=dict(path='/tmp/root-query128-review.json', sha256='1' * 64),
                    source_sha256={'/tmp/root-query128-review.json': '1' * 64})
    protected(prep, positive)
    rejected = []
    for field in ('default_off', 'dispatch_allowed', 'hold_reason', 'tokens', 'head', 'query_tile', 'resource',
                  'numerical_policy', 'inputs', 'full_references', 'immutable_learner_guard', 'root_source_admission', 'source_sha256'):
        bad = copy.deepcopy(positive)
        bad[field] = 'mutated'
        try:
            protected(prep, bad)
        except (ValueError, TypeError, AttributeError, KeyError):
            rejected.append(field)
        else:
            raise ValueError('Changed admission accepted: ' + field)
    default_outputs = {}
    for path in (WORKER, READER):
        process = subprocess.run([sys.executable, str(path)], text=True, capture_output=True, check=True, timeout=10)
        require(json.loads(process.stdout) == dict(dispatch_allowed=False, GPU_framework_calls=0), 'Actual default-off CLI changed')
        default_outputs[path.name] = json.loads(process.stdout)
    with tempfile.TemporaryDirectory(prefix=STEM + '_CPU_', dir=HERE) as directory:
        held = Path(directory) / 'held.json'
        write(held, dict(preparation=str(held), default_off=True, dispatch_allowed=False, hold_reason='held'))
        process = subprocess.run([sys.executable, str(WORKER), '--run', '--plan', str(held), '--output', str(Path(directory) / 'forbidden')],
                                 text=True, capture_output=True, timeout=10)
        require(process.returncode != 0 and 'Explicit root admission required before payloads' in process.stderr
                and not (Path(directory) / 'forbidden').exists(), 'Actual held --run must reject before payload/lease/framework/output')
    require(not any(name in sys.modules for name in ('numpy', 'torch', 'triton', 'safetensors')), 'Source preparation imported framework')
    proof = dict(status='RETAINED_ONE_HEAD_QUERY128_SOURCE_HEADER_READY_PENDING_ROOT_ADMISSION', created_utc=datetime.now(timezone.utc).isoformat(),
                 worker_sha256=sha(WORKER), kernel_sha256=sha(KERNEL), reader_sha256=sha(READER), inherited_kernel=small_link(original_kernel),
                 full_source_inverse=True, kernel_seams=seams, numerical_policy=POLICY, same_input_reference_count=4,
                 archive_headers=headers, reference_headers=reference_headers, binary_payload_reads=0, binary_full_hash_reads=0,
                 bounded_header_bytes=sum(row['bytes_read'] for row in [*headers.values(), *reference_headers.values()]),
                 payload_hash_and_runtime_sharedK_join_deferred_to_root_admitted_worker=True,
                 source_equations_and_FP32_before_BF16_shared_casts=True, original_full_key_mask_preserved=True,
                 query_row_partition_integer_checks=tails, actual_default_off_outputs=default_outputs,
                 actual_held_run_rejected_before_output=True, rejected_admission_mutations=rejected,
                 CPU=dict(affinity=[45], math_threads=1, seconds=time.monotonic() - started,
                          peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, AS_limit_bytes=2 * 2**30),
                 framework_imports=0, GPU_calls=0, model_loads=0, new_FP64_GEMMs=0,
                 synthetic_numerical_or_long_context_fixtures=0, training_quality_or_performance_claim=False,
                 analytical_single_FP32_matrix_bytes=dict(dense_one_head=7437 * 7437 * 4, tile128_one_head=128 * 7437 * 4,
                                                         original_BF16_mask_resident=7437 * 7437 * 2,
                                                         measured_peak_or_capacity=False))
    write(PROOF, proof)
    project_names = ['e2b_attention_candidate_v2_integration.py', 'e2b_actor_density_v1.py', 'e2b_owner_snapshot_v2.py',
                     'e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1.py',
                     'e2b_global_triangular_qk_operation_resume_20261008_v2.py', 'e2b_global_triangular_qk_numerics_resume_20261008_v1.py',
                     'e2b_query_tiled_attention_readout_resume_20261008.py', 'e2b_gelu_product_backward_readout_resume_20261008.py',
                     'sft31_attention_tail_audit_v1.py', 'e2b_grpo_native_v5.py', 'e2b_grpo_native_v2.py', 'e2b_offpolicy_admission_v1.py']
    paths = [WORKER, KERNEL, READER, Path(__file__), PROOF, original_kernel, old_path, rank_path,
             *[HERE / name for name in project_names], HERE.parent / 'gpu_queue.py', ROOT / 'benchmarks/gpu_setup/run.py', gemma,
             ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/utils/checkpoint.py',
             ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/version.py',
             *[Path(link['path']) for link in old['earned_evidence'].values()]]
    prep['source_sha256'] = {link['path']: link['sha256'] for link in map(small_link, paths)}
    write(PREP, prep)
    manifest = dict(label=STEM + '_gpu0_v1', kind='diagnostic', diagnostic_timing=True,
                    default_off=True, dispatch_allowed=False, hold_reason=prep['hold_reason'], automatic_promotion=False,
                    decision=prep['decision'], gpus=[0], cpu_threads=1, worker_threads=1, max_ram_gib=8,
                    timeout_seconds=110, max_gpu_memory_mib={'0': 4096}, environment={},
                    command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(WORKER), '--run', '--plan',
                             str(HERE / (STEM + '_admitted_plan_v1.json')), '--output', '{output}'],
                    source_sha256={**prep['source_sha256'], str(PREP): sha(PREP)})
    import importlib.util
    spec = importlib.util.spec_from_file_location('_query128_queue_source_validate', HERE.parent / 'gpu_queue.py')
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    queue.validate(manifest, verify_sources=True)
    write(MF, manifest)
    reader_manifest = dict(label=STEM + '_independent_CPU_v1', kind='cpu', diagnostic_timing=True,
                           default_off=True, dispatch_allowed=False, hold_reason='Completed exact root-admitted GPU0 receipt and bounded CPU admission required.',
                           automatic_promotion=False, gpus=[], cpu_threads=1, worker_threads=1, max_ram_gib=2,
                           timeout_seconds=120, max_gpu_memory_mib={}, environment={},
                           decision='Reproduce all8 full head0 FW/VJP output/reference metrics and closed lease/source/numerical-first timing evidence; no GPU/new references/quality promotion.',
                           command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(READER), '--run', '--job',
                                    str(ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']),
                                    '--plan', manifest['command'][4], '--manifest', str(HERE / (STEM + '_manifest_admitted_v1.json')),
                                    '--output', '{output}'], source_sha256=manifest['source_sha256'])
    queue.validate(reader_manifest, verify_sources=True)
    write(HERE / (STEM + '_CPU_manifest_preparation_v1.json'), reader_manifest)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status='READY_HELD_RETAINED_ONE_HEAD_QUERY128', preparation=small_link(PREP), manifest=small_link(MF),
                         proof=small_link(PROOF), source_pins=len(prep['source_sha256']), CPU_seconds=time.monotonic() - started)))


if __name__ == '__main__':
    main()
