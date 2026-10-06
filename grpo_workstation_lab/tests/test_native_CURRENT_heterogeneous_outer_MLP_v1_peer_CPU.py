"""Independent new admission/predecessor negatives; saved metadata only."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import native_CURRENT_heterogeneous_outer_MLP_runtime_v1 as runtime
import native_CURRENT_heterogeneous_outer_MLP_gate_v1 as gate
import launch_native_CURRENT_heterogeneous_outer_MLP_parent_v1 as parent


class Peer(unittest.TestCase):
    def test_stale_saved_admission_refuses_before_authoritative_device_query(self):
        import torch
        import qat_full_update as identities
        path = LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTEIGHTASYNC1/manifest.json'
        manifest = json.loads(path.read_text())
        saved = json.loads((path.parent / 'parent_admission_v1.json').read_text())
        obj = runtime.CurrentRuntime.__new__(runtime.CurrentRuntime)
        obj.manifest, obj.args = manifest, SimpleNamespace(runtime_manifest=path)
        query = SimpleNamespace(get_device_properties=lambda *args: self.fail('Device properties must remain unreachable'))
        obj.namespace = {'torch': SimpleNamespace(device=torch.device, cuda=query),
            'dist': SimpleNamespace(get_rank=lambda: 0),
            '_GROUP': {'rollouts': [SimpleNamespace(segments=[SimpleNamespace(input_ids=(0, 0))])]}}
        original_read = Path.read_text
        for field, wrong in (('manifest_sha256', '0' * 64), ('source_sha256', {})):
            admission = {**saved, field: wrong}
            def read(value, *args, **kwargs):
                return json.dumps(admission) if value == path.parent / 'parent_admission_v1.json' else original_read(value, *args, **kwargs)
            with self.subTest(field=field), patch.object(Path, 'read_text', read), \
                    patch.object(identities, 'verify_rank_device_identity') as device, self.assertRaises(ValueError):
                obj.attention_admission(torch.device('cuda', 0))
            device.assert_not_called()
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_new_parent_source_gate_holds_absent_predecessor_before_live_gate(self):
        packet_path = LAB / 'reports/native_CURRENT_heterogeneous_outer_MLP_v1_CPU_candidate.json'
        packet_ref = {'path': str(packet_path), 'sha256': gate.sha(packet_path)}
        packet = json.loads(packet_path.read_text())
        review_ref = {'path': str(LAB / 'CPU_peer_review_fixture.json'), 'sha256': '0' * 64}
        review = {'kind': 'native_CURRENT_heterogeneous_outer_MLP_v1_independent_source_review',
            'status': 'pass_CPU_source_scope_only', 'independent_review': True,
            'reviewed_packet': packet_ref, 'source_sha256': packet['source_sha256']}
        absent = {'path': str(LAB / 'CPU_peer_UNEARNED_full_predecessor.json'), 'sha256': '0' * 64}
        manifest = {'source_sha256': {}, 'heterogeneous_execution': {'profile': gate.PROFILE,
            'source_packet': packet_ref, 'independent_review': review_ref,
            'selector_source_packet': gate.SELECTOR_PACKET, 'selector_source_review': {},
            'actual_predecessor_full_cycle': absent}}
        actual_checked = gate.checked
        def checked(ref):
            return review if ref == review_ref else actual_checked(ref)
        # Reuse earned old numeric/selector reviews. The NEW predecessor gate
        # remains actual; the review dictionary above is a memory-only fixture.
        with patch.object(parent, '_original_candidate_gate'), \
                patch.object(vars(gate)['__gate_source'], 'source_gate', return_value={'source_sha256': {}}), \
                patch.object(gate, 'checked', side_effect=checked), \
                patch.object(gate, 'selector_evidence', return_value=({}, {})), \
                patch.object(parent.c, 'live_preflight') as live, self.assertRaises(FileNotFoundError):
            parent.candidate_source_gate(manifest)
        live.assert_not_called()


if __name__ == '__main__':
    unittest.main()
