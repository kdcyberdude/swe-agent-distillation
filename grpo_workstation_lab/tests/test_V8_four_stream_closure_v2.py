"""CPU-only synthetic four closure checks; saved two JSON is schema input only."""
import copy
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from unittest.mock import patch
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration')]
import root_close_actual_V8_global8767_four_stream_v2 as global_closure
import root_close_actual_V8_local8767_four_stream_v2 as local_closure


def fixture(helper):
    case = 'global' if helper is global_closure else 'local'
    out = LAB / 'experiments' / ('V8' + case.upper() + '8767TWOSTREAM5090V1')
    report = json.loads((out / 'rank_0_result.json').read_text())
    started = json.loads((out / 'rank_0_started.json').read_text())
    scope = json.loads((out / 'two_stream_scope_closed_v1.json').read_text())
    owner = json.loads((out / 'parent_owned_v1.json').read_text())
    manifest = json.loads((LAB / 'configs' / ('V8_' + case + '8767_four_stream_component_v2.json')).read_text())
    owner['unit'] = manifest['unit']; owner['control_group'] = '/system.slice/' + owner['unit']
    for row in (report, started, scope):
        row['contract'] = copy.deepcopy(manifest['component_contract'])
        row['source_sha256'] = dict(manifest['source_sha256'])
    readout = report['runs']['candidate']['readout']
    readout.update(mode='four_stable_streams_original_inner_calls', max_pending_calls=4,
        stream_count=4, stream_handles=[101, 102, 103, 104])
    scope['scope'].update(max_pending_calls=4, stream_handles=readout['stream_handles'], fenced_streams=[True] * 4)
    for memory in [run['actual_owned_memory'] for run in report['runs'].values()] + [report['actual_owned_memory']]:
        memory['cgroup'] = str(Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/'))
    return started, report, scope, manifest, owner, report['manifest_sha256']


class Checks(unittest.TestCase):
    def test_synthetic_four_pass_wrong_mode_pending_and_bytes_refuse(self):
        for helper in (global_closure, local_closure):
            started, report, scope, manifest, owner, msha = fixture(helper)
            classify = lambda row: helper.classify('four_stream', {'Result': 'success', 'ExecMainStatus': '0'}, started, row, manifest, owner, msha)
            self.assertTrue(classify(report)['strict_component_qualified'])
            helper.require_scope_closed(scope, report, manifest, owner, msha)
            for key, value in [('mode', 'two_stable_streams_original_inner_calls'), ('max_pending_calls', 2)]:
                wrong = copy.deepcopy(report); wrong['runs']['candidate']['readout'][key] = value
                with self.assertRaises(RuntimeError): classify(wrong)
            wrong = copy.deepcopy(report); wrong['checks']['candidate']['dK']['raw_bytes_exact'] = False
            wrong['strict_component_pass'] = False; wrong['status'] = 'strict_component_failed'
            self.assertFalse(classify(wrong)['strict_component_qualified'])
            wrong = copy.deepcopy(scope); wrong['scope']['fenced_streams'][1] = False
            with self.assertRaises(RuntimeError): helper.require_scope_closed(wrong, report, manifest, owner, msha)
            wrong = copy.deepcopy(report); wrong['source_sha256']['fake'] = 'bad'
            with self.assertRaises(RuntimeError): classify(wrong)

    def test_live_main_owner_namespace_and_exact_original_close_code(self):
        for helper in (global_closure, local_closure):
            self.assertIs(helper.main.__globals__, vars(helper))
            self.assertIs(helper.immutable_inputs.__globals__, vars(helper))
            self.assertIs(helper.close.__globals__['classify'], helper.classify)
            self.assertIs(helper.close.__globals__['completed_links'], helper.completed_links)
            self.assertIs(helper.close.__code__, global_closure.source_stream_closure.close.__code__)
            seen = []
            with patch.object(sys, 'argv', ['close']), patch('sys.stdout', new_callable=io.StringIO) as output:
                helper.main()
            self.assertTrue(json.loads(output.getvalue())['CPU_dry_only'])
            with patch.object(helper, 'close', side_effect=lambda component: seen.append((component, helper.EXPECTED_OWNER))), \
                    patch.object(sys, 'argv', ['close', '--execute', '--expected-main', '123', '--expected-start', '456', '--expected-invocation', 'a' * 32]):
                helper.main()
            self.assertEqual(seen, [('four_stream', (123, 456, 'a' * 32))])
            helper.EXPECTED_OWNER = None

    def test_synthetic_full_BF16_headers_and_wrong_length_refuse(self):
        for helper in (global_closure, local_closure):
            dimension, kv = helper.CASE['dimension'], helper.CASE['kv_heads']
            shapes = {'forward': [1, 8767, 32, dimension], 'dQ': [1, 32, 8767, dimension],
                'dK': [1, kv, 8767, dimension], 'dV': [1, kv, 8767, dimension]}
            with tempfile.TemporaryDirectory(prefix='four_stream_header_CPU_') as directory:
                path = Path(directory) / 'synthetic_header_only.safetensors'
                def write():
                    header = json.dumps({label: {'dtype': 'BF16', 'shape': shape} for label, shape in shapes.items()}).encode()
                    path.write_bytes(struct.pack('<Q', len(header)) + header)
                write(); helper.tensor_header_shapes(path)
                shapes['dV'][2] = 8766; write()
                with self.assertRaises(RuntimeError): helper.tensor_header_shapes(path)


if __name__ == '__main__': unittest.main()
