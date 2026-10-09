"""Source-only frozen packet: exact retained joins before current full-F64 VJP."""
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require, sha, read, write
from e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1 import attention_source

STEM = 'e2b-current-attention-vjp-resume-20261009'
WORKER = HERE / 'e2b_current_attention_vjp_resume_20261009_v1.py'
READER = HERE / 'e2b_current_attention_vjp_readout_resume_20261009_v1.py'
PREP = HERE / (STEM + '-preparation-v1.json')
AP = HERE / (STEM + '-admitted-plan-v1.json')
PROOF = HERE / (STEM + '-source-proof-v1.json')
MF = HERE / (STEM + '-manifest-preparation-v1.json')
CPU_MF = HERE / (STEM + '-CPU-manifest-preparation-v1.json')


def ref(path):
    return dict(path=str(path), sha256=sha(path))


def header(link):
    path = Path(link['path'])
    with path.open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        require(0 < size <= 65536, 'Bounded retained safetensors header required')
        metadata = json.loads(stream.read(size))
    maximum = 0
    for entry in metadata.values():
        begin, end = entry['data_offsets']
        require(entry['dtype'] == 'BF16' and end - begin == 2 * math.prod(entry['shape']), 'Actual BF16 represented extent required')
        maximum = max(maximum, end)
    require(8 + size + maximum == path.stat().st_size, 'Actual tensor extent/file size differs')
    return metadata, size


def tiny_reference():
    """Analytic full shared-head attention VJP checked against finite differences."""
    q = [[[.2, -.1], [.3, .4], [-.2, .1]], [[.1, .5], [-.3, .2], [.4, -.2]]]
    k = [[.4, -.2], [-.1, .3], [.2, .5]]
    v = [[.3, .1], [-.2, .4], [.6, -.1]]
    go = [[[.2, -.3], [.4, .1], [-.2, .5]], [[-.4, .2], [.1, .3], [.2, -.1]]]
    def evaluate(q, k, v):
        value = 0.
        gradients = (copy.deepcopy(q), copy.deepcopy(k), copy.deepcopy(v))
        for tensor in gradients:
            def zero(x):
                for i, item in enumerate(x):
                    if isinstance(item, list):
                        zero(item)
                    else:
                        x[i] = 0.
            zero(tensor)
        gq, gk, gv = gradients
        for head in range(2):
            for row in range(3):
                score = [sum(q[head][row][d] * k[col][d] for d in range(2)) for col in range(row + 1)]
                exp = [math.exp(s - max(score)) for s in score]
                p = [x / sum(exp) for x in exp]
                dp = [sum(go[head][row][d] * v[col][d] for d in range(2)) for col in range(row + 1)]
                dot = sum(a * b for a, b in zip(dp, p))
                ds = [p[col] * (dp[col] - dot) for col in range(row + 1)]
                for d in range(2):
                    value += go[head][row][d] * sum(p[col] * v[col][d] for col in range(row + 1))
                    gq[head][row][d] += sum(ds[col] * k[col][d] for col in range(row + 1))
                    for col in range(row + 1):
                        gk[col][d] += ds[col] * q[head][row][d]
                        gv[col][d] += p[col] * go[head][row][d]
        return value, gradients
    _, gradients = evaluate(q, k, v)
    errors = []
    for tensor, gradient in zip((q, k, v), gradients):
        entries = [(tensor[head][row], gradient[head][row]) for head in range(2) for row in range(3)] if tensor is q else list(zip(tensor, gradient))
        for data_row, grad_row in entries:
            for feature in range(2):
                original = data_row[feature]
                data_row[feature] = original + 1e-6
                plus = evaluate(q, k, v)[0]
                data_row[feature] = original - 1e-6
                minus = evaluate(q, k, v)[0]
                data_row[feature] = original
                errors.append(abs((plus - minus) / 2e-6 - grad_row[feature]))
    require(len(errors) == 24 and max(errors) < 2e-9, 'Full causal/shared-head reference finite-difference regression failed')
    return dict(cases=24, absolute_tolerance=2e-9, maximum_absolute_error=max(errors), incoming_gradient_fixed=True,
                scope='Tiny analytic reference only; no current GPU numerical qualification earned by this CPU regression.')


def main():
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    require(os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Source CPU45/empty CUDA required')
    current_path = HERE / 'e2b_global_triangular_qk_current_all8_independent_readout_result_resume_20261008_v1.json'
    old_path = HERE / 'e2b-attention-bmm-alignment-resume-20261008-capture-allheads-readout-result-v3.json'
    current, old = read(current_path), read(old_path)
    require(current['status'] == 'ACTUAL_CURRENT_ALL8_QK_SOURCE_AND_F64_PASS' and current['all8_candidate_arithmetic_qualified']
            and old['capture_verified'] and old['incoming_QK_is_native_dQ_A'] and old['represented_heads'] == list(range(8))
            and old['input_tokens'] == current['fixture']['actual_current_call']['tokens'] == 7437, 'Retained actual input cases required')
    fixture = {key: current['fixture'][key] for key in ('path', 'sha256', 'bytes')}
    qk_header, qk_size = header(fixture)
    payloads = {}
    for key, rows, name in (('forward_AV', old['operations'], 'forward-AV'), ('backward_dQ', old['operations'], 'backward-QK-1'), ('incoming_AV', old['incoming_gradients'], 'incoming-AV')):
        row = next(value for value in rows if value['name'] == name)
        link = {**row['proof'], 'bytes': Path(row['proof']['path']).stat().st_size}
        metadata, _ = header(link)
        require(set(metadata) == set(row['tensors']) and all(metadata[k]['shape'] == row['tensors'][k]['represented_shape'] for k in metadata), 'Actual retained head representation differs')
        payloads[key] = link
    begin, end = qk_header['shared_key']['data_offsets']
    digest = hashlib.sha256()
    with Path(fixture['path']).open('rb') as stream:
        stream.seek(8 + qk_size + begin)
        remaining = end - begin
        while remaining:
            block = stream.read(min(remaining, 65536))
            require(bool(block), 'Current shared-K payload truncated')
            digest.update(block)
            remaining -= len(block)
    native_dq = next(row for row in old['operations'] if row['name'] == 'backward-QK-1')
    require(digest.hexdigest() == native_dq['tensors']['B']['payload_sha256'], 'Current shared-K does not join actual retained dQ B')
    before, after = attention_source()
    require(after.replace('scores = _scores(query, key)', 'scores = torch.matmul(query, key.transpose(2, 3))') == before, 'Original whole-attention source inverse differs')
    for path in (WORKER, READER, Path(__file__).resolve()):
        ast.parse(path.read_text())
    text = WORKER.read_text()
    for equation in ('ctx.save_for_backward(query, key)', 'gq = torch.bmm(gradient.reshape(8, n, n), key.reshape(8, n, 512)).reshape(query.shape)',
                     'gkt = torch.bmm(query.reshape(8, n, 512).transpose(1, 2), gradient.reshape(8, n, n))',
                     'return gq, gkt.transpose(1, 2).reshape(key.shape)', 'ds64 = probability * (dp64 - (dp64 * probability).sum(-1, keepdim=True))',
                     "reference = dict(Y=y64, gQ=ds64 @ k64, per_head_gK=ds64.T @ q64, per_head_gV=probability.T @ incoming64)"):
        require(text.count(equation) == 1, 'Original native backward/full reference equation changed')
    finite_difference = tiny_reference()
    proof = dict(status='SOURCE_ONLY_CURRENT_JOINED_FULL_F64_VJP_READY', source_attention_inverse_exact=True,
                 native_dense_QK_backward_equations_unchanged=True, shared_K_BF16_payload_join=dict(sha256=digest.hexdigest(), bytes=end - begin, equal=True),
                 runtime_joins_required=['Exact native probability, AV output, dScore and dQ on actual retained all8 incoming AV.', 'Both current all8 native/candidate raw QK BF16 outputs exactly replay independently earned retained arrays.'],
                 current_incoming_AV_provenance_not_yet_earned=True, finite_difference=finite_difference,
                 stop_first_identity_failure=True, stop_first_candidate_strict_failure=True, new_F64_QK_GEMMs=0,
                 first_failure_or_incoming_difference_retained=True, native_reference_failures_are_diagnostic=True,
                 numerical_policy=dict(BF16_ULP_multiplier=1.5, global_RMS_allowance=1e-6, each_row_relative_RMSE=.0045, exact_zero_row_budget=0.),
                 no_training_or_NLL_rerun=True, automatic_promotion=False, actual_source_only_framework_calls=0,
                 prospective_cost=dict(GPU=1, CPU=1, math=1, RAM_GiB=16, GPU_MiB=12288, worker_seconds=270, queue_seconds=300,
                                       retained_GiB=3, reader_CPU=1, reader_RAM_GiB=2, reader_seconds=120),
                 cost_decision='Reuse all eight earned full raw-QK FP64 references, no model load and no timing screen. Exact retained joins resolve whether existing actual incoming AV is valid. Then at most8 heads×5 FP64 GEMMs plus reductions, stopping first strict failure; native/candidate and per-head/shared reductions assessed separately. A short score-only check cannot establish the affected full VJP.',
                 CPU=dict(affinity=[45], seconds=time.monotonic() - started, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))
    write(PROOF, proof)
    base = read(HERE / 'e2b_global_triangular_qk_current_all8_preparation_resume_20261008_v1.json')
    bw = read(HERE / 'e2b_global_triangular_qk_native_backward_preparation_gpu1_resume_20261008_v2.json')
    capture = read(HERE / 'e2b-attention-bmm-alignment-resume-20261008-capture-allheads-admitted-plan-v3.json')
    sources = {}
    for inventory in (base['source_sha256'], bw['source_sha256'], capture['source_sha256']):
        for path, digest in inventory.items():
            require(path not in sources or sources[path] == digest, 'Frozen source cohorts conflict: ' + path)
            sources[path] = digest
    for path in (WORKER, READER, Path(__file__).resolve(), PROOF, current_path, old_path,
                 HERE / 'e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1.py'):
        sources[str(path)] = sha(path)
    require(all(Path(path).stat().st_size <= 64 * 2**20 and sha(path) == digest for path, digest in sources.items()), 'Source archive/current source pin changed')
    prep = dict(schema='e2b_current_joined_attention_full_F64_VJP_preparation_v1', default_off=True, dispatch_allowed=False,
                hold_reason='Root source/admission and leased G1 required; diagnostic only, may overlap disjoint owned jobs without timing claims.',
                preparation=str(PREP), worker=str(WORKER), worker_sha256=sha(WORKER), UUID=base['UUID'], tokens=7437,
                query_stride=current['fixture']['actual_current_call']['query']['stride'], current_fixture=fixture,
                current_all8_audit=ref(current_path), retained_AV_dQ_audit=ref(old_path), retained_payloads=payloads,
                QK_references=current['references'], QK_outputs=current['retained_arrays'], native_library=base['native_library'], forward_library=base['forward_library'],
                vendor_versions=base['vendor_versions'], Torch_git='cf30153c4c131c8164ee7798e5022d810682e2cb',
                numerical_policy=proof['numerical_policy'], source_sha256=sources, CPU_interface_proof=ref(PROOF),
                resource=proof['prospective_cost'], decision=proof['cost_decision'], objective_and_quality_scope='Operation-level original current rank1 warmup full-attention FW/VJP; no optimizer updates, no fullsix training quality/speed claim.',
                automatic_promotion=False)
    write(PREP, prep)
    manifest = read(HERE / 'e2b_global_triangular_qk_current_all8_manifest_preparation_resume_20261008_v1.json')
    label = 'e2b_current_attention_VJP_joined_resume_20261009_gpu1_v1'
    manifest.update(label=label, default_off=True, timeout_seconds=300, hold_reason=prep['hold_reason'], decision=prep['decision'],
                    command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(WORKER), '--run', '--plan', str(AP), '--output', '{output}'],
                    source_sha256={**sources, str(PREP): sha(PREP)})
    spec = importlib.util.spec_from_file_location('_e2b_current_VJP_source_queue', HERE.parent / 'gpu_queue.py')
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    queue.validate(manifest, verify_sources=False)
    write(MF, manifest)
    cpu = dict(label='e2b_current_attention_VJP_joined_independent_CPU_resume_20261009_v1', kind='cpu', gpus=[], cpu_threads=1, worker_threads=1,
               max_ram_gib=2, timeout_seconds=150, max_gpu_memory_mib={}, environment={}, diagnostic_timing=True, default_off=True, dispatch_allowed=False,
               hold_reason='Actual GPU job completion/receipt and root CPU admission required; not dispatched by preparation.',
               decision='Independently re-read immutable operation/source/archive/retained references and assess unchanged numerical budgets; no GPU calls or new references.',
               command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(READER), '--run', '--job', str(ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label), '--plan', str(AP), '--output', '{output}'],
               source_sha256={**sources, str(PREP): sha(PREP)}, automatic_promotion=False)
    queue.validate(cpu, verify_sources=False)
    write(CPU_MF, cpu)
    require(not any(module in sys.modules for module in ('numpy', 'torch', 'triton', 'safetensors')), 'Source preparation imported framework')
    print(json.dumps(dict(preparation=ref(PREP), manifest=ref(MF), CPU_manifest=ref(CPU_MF), proof=ref(PROOF), pins=len(sources), source_CPU_seconds=time.monotonic() - started)))


if __name__ == '__main__':
    main()
