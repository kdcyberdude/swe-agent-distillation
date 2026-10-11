"""Fresh original lease admission with an extra retained-native payload check."""
import argparse
import json
import os
from pathlib import Path

base = __import__('baseline32k-large-attention-fused-op-integration-root-v2')
old = base.old
worker = __import__('baseline32k-large-attention-fused-direct-delta-worker-v1')
native_gate = '''    baseline = plan['native_VJP_baseline']
    item = baseline['payload']; path = Path(item['path'])
    require(item['bytes'] <= 32*2**20 and worker.stable_stat(path) == baseline['payload_stable_stat']
        and path.stat().st_size == item['bytes'] and sha(path) == item['sha256']
        and worker.stable_stat(path) == baseline['payload_stable_stat'],
        'Independently streamed unchanged earned native VJP payload')
'''
edits = base.edits + [
    ("('root-review-v2.json', 'manifest-v2.json')", "('root-review-v1.json', 'manifest-v1.json')"),
    ('timeout_seconds=120', 'timeout_seconds=45'),
    ('    additional[str(Path(old.__file__).resolve())] = sha(old.__file__)',
     '    additional[str(Path(old.__file__).resolve())] = sha(old.__file__)\n'
     '    additional[str(Path(base.__file__).resolve())] = sha(base.__file__)'),
    ('    sys.path.insert(0, str(HERE.parent))',
     native_gate + '    sys.path.insert(0, str(HERE.parent))'),
    ('            fixture_payloads_independently_streamed=True, fixture_payload_bytes=plan[\'payload_bytes\'],',
     '            fixture_payloads_independently_streamed=True, fixture_payload_bytes=plan[\'payload_bytes\'],\n'
     '            native_VJP_payload_independently_streamed=True, native_VJP_payload=baseline[\'payload\'],\n'
     '            native_VJP_payload_stat=baseline[\'payload_stable_stat\'],'),
    ('Historical1924 whole-attention arithmetic only; no current32K speed, full model, quality or sustained MFU qualification.',
     'Historical1924 candidate-only gradient difference from earned native; no oracle/control rerun, training or speed qualification.'),
]
admit = worker.operation.numeric.private(old.admit, edits,
    dict(old.admit.__globals__, worker=worker, old=old, base=base,
         PREFIX='baseline32k-large-attention-fused-direct-delta-', __file__=__file__))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46},
                       'Root CPU46 only')
        print(json.dumps(admit()))
    else:
        print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"fixture_payload_reads":0}')
