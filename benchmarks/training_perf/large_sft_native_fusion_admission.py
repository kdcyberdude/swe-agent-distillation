"""CPU admission of closed native-fusion operation gates before a model pilot."""
import argparse
from datetime import datetime,timezone
from pathlib import Path

try:
    from . import large_sft_run as base
except ImportError:
    import large_sft_run as base


def operation_gate(label,result):
    if '-odd-' in label:
        assert result['passed'] and len(result['cases']) == 8
        assert {row['classes'] for row in result['cases']} == {32101,32142,32157,32212}
        assert {row['incoming'] for row in result['cases']} == {'actual','seeded_dense'}
        assert all(row['passed'] and row['delta_bytes_equal'] and row['max_absolute_difference'] == 0
            for row in result['cases'])
        return
    assert result['candidate_selected_screen_pass'] and result['native_selected_screen_pass']
    assert not result['candidate_outlier_review_required'] and not result['native_outlier_review_required']
    assert all(result['semantics'][arm]['passed'] for arm in ('native','candidate'))
    assert result['full_forward_bit_comparison']['passed']
    assert result['full_forward_bit_comparison']['different_BF16_bit_patterns'] == 0
    if '-delta-full-' in label:
        assert result['full_gradient_bytes_equal_current'] == [True,True,True]


def canonical(command):
    return [str(Path(part).resolve()) if part.startswith('/') else part for part in command]


def admit(plan,jobs):
    closed = {}
    evidence = {}
    for label in plan['native_fusion_required_closed_operation_jobs']:
        job = jobs/label
        queue,launch,receipt = (base.read(job/name) for name in ('job.json','launch.json','receipt.json'))
        assert queue['label'] == receipt['label'] == label
        assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt.get('timed_out')
        assert launch['job_sha256'] == base.sha(job/'job.json')
        assert launch['source_sha256'] == queue['source_sha256']
        assert queue['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6))
        assert launch['uuids'] == plan['GPU_UUIDs']
        expected = [part.replace('{output}',str((job/'worker').absolute())) for part in queue['command']]
        assert canonical(expected) == canonical(launch['command']) == canonical(receipt['command'])
        for digest in queue['source_sha256'].values():assert base.sha(job/'sources'/digest) == digest
        path = job/('worker/screen/result.json' if '-odd-' in label else 'worker/result.json')
        result = base.read(path);operation_gate(label,result)
        for source,digest in result.get('candidate_source_identities',{}).get('files',{}).items():
            assert queue['source_sha256'][source] == digest
        for source,digest in result.get('evidence_sha256',{}).items():
            assert source not in evidence or evidence[source] == digest
            evidence[source] = digest
        closed[label] = dict(receipt=dict(path=str((job/'receipt.json').absolute()),sha256=base.sha(job/'receipt.json')),
            result=dict(path=str(path.absolute()),sha256=base.sha(path)),passed=True)
    assert len(closed) == 8
    for path,digest in evidence.items():assert base.sha(path) == digest
    return dict(schema='large_sft_native_fusion_operation_admission_v1',
        utc=datetime.now(timezone.utc).isoformat(),admitted=True,closed_jobs=closed,
        original_input_evidence_sha256=evidence,all_native_byte_and_fixed_numerical_gates_preserved=True,
        model_performance_qualified=False,training_quality_qualified=False,
        scope='Closed operation receipts/source/UUID/command/input joins only. Two-update model state identity, actual speed and later600s/quality remain required.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--jobs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args = parser.parse_args()
    assert not args.output.exists()
    result = admit(base.read(args.plan),args.jobs)
    result['admission_source_sha256'] = base.sha(__file__)
    base.write(args.output,result)


if __name__ == '__main__':main()
