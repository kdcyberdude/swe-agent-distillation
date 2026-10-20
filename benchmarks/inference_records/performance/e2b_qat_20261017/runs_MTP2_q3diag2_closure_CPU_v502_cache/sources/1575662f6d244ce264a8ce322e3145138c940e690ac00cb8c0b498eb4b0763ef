"""Admit a numerical query3 performance diagnostic with quality explicitly pending."""
import argparse
import hashlib
import json
from pathlib import Path

from inference_adk_qat_mtp2_fd_adk import main as native_main

PROTOCOL = 'query3_numerical_performance_diagnostic_v1'
WORKER = 'inference_adk_qat_mtp_query3_worker.MtpQuery3WorkerExtension'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_numerical(proof):
    rows = proof['per_architecture']
    if len(rows) != 2 or {row['architecture'] for row in rows} != {'sm120', 'sm89'}:
        raise ValueError('Require actual-input arithmetic on both architectures')
    for row in rows:
        numeric = row['numerical_CPU']
        cases = numeric['cases']
        if (row['numerical_gate_passed'] is not True or numeric['passed'] is not True
                or numeric['CUDA_initialized'] is not False
                or [case['context_index'] for case in cases] != list(range(120))
                or sum(case['queries'] for case in cases) != 360
                or not all(case['passed'] is True for case in cases)
                or not all(numeric[name] is True for name in ('own_graph_eager_words_verified',
                    'all_full_outputs_finite', 'original_live_candidate_words_verified'))
                or row['original_model_token_gate_passed'] is not False
                or row['task_quality_qualified'] is not False):
            raise ValueError('Incomplete arithmetic evidence or undeclared quality promotion')
        for case in cases:
            for name in ('native', 'query3'):
                error = case['errors'][name]
                if not (0 <= error['normalized_RMS_error'] <= .0078125
                        and 0 <= error['max_excess_over_reference_RMS'] <= .0625):
                    raise ValueError('Original reference error budgets failed')
            if not 0 <= case['errors']['candidate_to_native']['normalized_RMS_error'] <= .015625:
                raise ValueError('Original candidate/native budget failed')


def validate_diagnostic(spec):
    proofs = {}
    for name, item in spec['query3_diagnostic_evidence'].items():
        path = Path(item['path'])
        if sha(path) != item['sha256']:
            raise ValueError('Query3 diagnostic evidence changed: ' + name)
        proofs[name] = json.loads(path.read_text())
    protocol = proofs['protocol']
    if (protocol['protocol'] != PROTOCOL or protocol['quality_pending'] is not True
            or protocol['historical_token_witness_passed'] is not False
            or protocol['final_quality_protocol'] != 'frozen_benchmark_nonregression_v2'):
        raise ValueError('Require a prospective quality-pending numerical diagnostic')
    check_numerical(proofs['actual_numeric'])
    token = proofs['failed_token_witness']
    if (token['witness_passed'] is not False or len(token['per_architecture']) != 2
            or not all(row['witness_passed'] is False for row in token['per_architecture'])):
        raise ValueError('Preserve the original failed token verdict')
    if not (proofs['retention']['passed'] and proofs['git']['passed']
            and proofs['git']['all_current_bytes_match_committed_blobs']
            and proofs['shortlist']['operation_qualified']):
        raise ValueError('Require retained operation and actual-input evidence')
    decision = proofs['quality_decision']
    if (decision['protocol'] != protocol['final_quality_protocol']
            or decision['positive_loss_margin'] != 0
            or decision['original_reference_correct'] != dict(gsm8k=1088, humaneval=115, retrieval=18)):
        raise ValueError('Original frozen benchmark quality contract changed')
    code = Path(__file__).parent
    captured = (code / 'inference_adk_qat_query3_actual_worker.py').read_text()
    replacements = [
        ('import inference_adk_qat_query3_actual_capture as actual_capture\n', ''),
        ('actual_capture.wrap(query3.build(prefill._NATIVE),prefill._NATIVE)', 'query3.build(prefill._NATIVE)'),
        ('MtpQuery3ActualWorkerExtension', 'MtpQuery3WorkerExtension')]
    for before, after in replacements:
        if captured.count(before) != 1:
            raise ValueError('Captured worker source bridge changed')
        captured = captured.replace(before, after)
    if captured != (code / 'inference_adk_qat_mtp_query3_worker.py').read_text():
        raise ValueError('Serving worker differs beyond removing capture instrumentation')
    hashes = spec['prepared_sources_sha256']
    capture_label = proofs['actual_numeric']['per_architecture'][0]['original_GPU_receipt']['label']
    if not capture_label.startswith('adk-e2b-qat-q3-actual-inputs-'):
        raise ValueError('Unexpected actual-input capture cohort')
    for name in ('inference_adk_qat_query3_tile.py', 'inference_adk_qat_query3_policy.py',
                 'inference_adk_qat_mtp_query3_worker.py'):
        if sha(code / name) != hashes[name] or sha(Path(spec['prepared']) / name) != hashes[name]:
            raise ValueError('Qualified query3 implementation changed')
        for arch in ('sm120', 'sm89'):
            pins = proofs[arch+'_capture_recipe']['source_sha256']
            if pins.get(str(code / name)) != hashes[name]:
                raise ValueError('Serving source differs from the actual-input capture')
    for arch in ('sm120', 'sm89'):
        capture_worker = code / 'inference_adk_qat_query3_actual_worker.py'
        if proofs[arch+'_capture_recipe']['source_sha256'].get(str(capture_worker)) != sha(capture_worker):
            raise ValueError('Captured worker source changed')
    if hashes['inference_adk_qat_query3_tile.py'] != '6cacfe2812cee531ea14d49954e17309dce281a960a48b6c8b7a32dc1551c802':
        raise ValueError('Require the exact numerically qualified helper')
    flags = json.loads((Path(spec['prepared']) / 'run-config.json').read_text())['vllm_extra_args']
    if flags.count('--worker-extension-cls') != 1 or flags[flags.index('--worker-extension-cls')+1] != WORKER:
        raise ValueError('Require the uninstrumented guarded query3 worker')
    return dict(protocol=PROTOCOL, both_actual_arithmetic_gates_passed=True,
        captured_to_serving_source_inverse=True, historical_token_witness_passed=False,
        task_quality_qualified=False, final_quality_protocol=decision['protocol'],
        evidence_sha256={name:item['sha256'] for name,item in spec['query3_diagnostic_evidence'].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    proof = validate_diagnostic(json.loads(args.spec.read_text()))
    with (args.output.parent / 'query3_diagnostic_admission.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2)+'\n')
    native_main()


if __name__ == '__main__':
    main()
