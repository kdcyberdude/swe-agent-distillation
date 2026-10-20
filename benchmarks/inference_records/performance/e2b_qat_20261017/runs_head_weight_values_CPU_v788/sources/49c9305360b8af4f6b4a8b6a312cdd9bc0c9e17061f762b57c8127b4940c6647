"""Read-only checkpoint head/embedding value audit after a runtime alias rejection."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def audit(plan):
    for source, expected in plan['source_sha256'].items():
        assert sha(Path(source)) == expected
    checkpoint = Path(plan['checkpoint'])
    assert sha(checkpoint) == plan['checkpoint_sha256']
    with checkpoint.open('rb') as stream:
        header_bytes, = struct.unpack('<Q', stream.read(8))
        assert 0 < header_bytes <= 16 * 2**20
        header = json.loads(stream.read(header_bytes))
        tensors = {}
        for name in ('lm_head.weight', 'model.language_model.embed_tokens.weight'):
            row = header[name]
            assert row['dtype'] == 'BF16' and row['shape'] == [262144, 1536]
            begin, end = row['data_offsets']
            assert 0 <= begin < end and end - begin == math.prod(row['shape']) * 2
            assert 8 + header_bytes + end <= checkpoint.stat().st_size
            stream.seek(8 + header_bytes + begin)
            remaining, digest = end - begin, hashlib.sha256()
            while remaining:
                data = stream.read(min(2**20, remaining))
                assert data
                digest.update(data)
                remaining -= len(data)
            tensors[name] = dict(dtype=row['dtype'], shape=row['shape'], bytes=end - begin,
                                 sha256=digest.hexdigest())
    original = []
    for path in plan['qualified_operation_reports']:
        report = json.loads(Path(path).read_text())
        assert report['passed'] and report['mathematical_gates_passed']
        original.append(report['checkpoint_embedding_sha256'])
    assert len(original) == 2 and len(set(original)) == 1
    head, embedding = [tensors[name]['sha256'] for name in ('lm_head.weight', 'model.language_model.embed_tokens.weight')]
    return dict(passed=True, audit_complete=True, checkpoint=str(checkpoint),
        full_checkpoint_sha256=plan['checkpoint_sha256'], tensors=tensors,
        checkpoint_head_equals_embedding=head == embedding,
        qualified_original_native_head_sha256=original[0],
        qualified_native_head_matches_checkpoint_head=original[0] == head,
        qualified_native_head_matches_checkpoint_embedding=original[0] == embedding,
        embedding_tensor_metadata={name: row for name, row in header.items()
            if name != '__metadata__' and 'embed' in name and name.endswith('.weight')},
        GPU_or_model_imported=False, aliasing_or_precision_changed=False,
        numerical_or_quality_or_MFU_promoted=False,
        scope='Full checkpoint hash and exact BF16head/embedding byte ranges. Tensor value equality '
              'does not prove runtime object/storage identity or authorize a retie. Preserve the '
              'actual rejected runtime layout and qualify any storage change separately.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(json.loads(args.plan.read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'completion.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('passed', 'checkpoint_head_equals_embedding',
        'qualified_native_head_matches_checkpoint_head', 'qualified_native_head_matches_checkpoint_embedding')}))
