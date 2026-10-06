"""Independent synthetic admission checks; no Torch, payload or live actions."""
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import native_CURRENT_eight_async_gate_v1 as gate
import native_CURRENT_eight_async_runtime_v1 as runtime


class CPU(unittest.TestCase):
    def tearDown(self):
        self.assertNotIn('torch', sys.modules)

    def test_actual_step_allocator_refusals_leave_original_step_unreachable(self):
        events = []
        backend = ['cudaMallocAsync']
        capacity = [2**30, 24 * 2**30]
        peak = [7 * 2**30, 8 * 2**30]
        cuda = SimpleNamespace(memory=SimpleNamespace(get_allocator_backend=lambda: backend[0]),
            mem_get_info=lambda device: tuple(capacity), max_memory_allocated=lambda device: peak[0],
            max_memory_reserved=lambda device: peak[1])
        obj = SimpleNamespace(manifest={'resource_request': {
            'per_gpu_peak_vram_gib_estimate_by_index': [27, 27, 23, 23, 23, 27],
            'per_gpu_reserve_gib': .4}}, namespace={'torch': SimpleNamespace(cuda=cuda, device=lambda *args: args),
                'dist': SimpleNamespace(get_rank=lambda: 2), '_OPTIMIZER_STEPS': 0},
            closed=True, gated=True, require_ready_unchanged=lambda: events.append('ready'),
            _step=lambda policy, optimizer: events.append('Step') or 'original_guarded_step')
        aliases = {name: gate.ALLOCATOR for name in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF')}
        with patch.dict(os.environ, aliases), patch.object(gate, 'source_gate', side_effect=lambda m: events.append('source')):
            self.assertEqual(runtime.CurrentRuntime.step(obj, None, None), 'original_guarded_step')
            self.assertEqual(events, ['source', 'ready', 'Step'])
            for change, reset in (
                    (lambda: backend.__setitem__(0, 'native'), lambda: backend.__setitem__(0, 'cudaMallocAsync')),
                    (lambda: capacity.__setitem__(0, 0), lambda: capacity.__setitem__(0, 2**30)),
                    (lambda: peak.__setitem__(1, 24 * 2**30), lambda: peak.__setitem__(1, 8 * 2**30))):
                events.clear(); change()
                with self.assertRaises(ValueError): runtime.CurrentRuntime.step(obj, None, None)
                self.assertEqual(events, ['source']); reset()
            events.clear()
            with patch.dict(os.environ, {'PYTORCH_ALLOC_CONF': 'backend:native'}):
                with self.assertRaises(ValueError): runtime.CurrentRuntime.step(obj, None, None)
            self.assertEqual(events, ['source'])

    def test_actual_source_gate_exact_peer_and_actual_component_links(self):
        packet = json.loads(gate.PACKET.read_text())
        packet_ref = {'path': str(gate.PACKET), 'sha256': 'a7fb050a69cf2631260cedd8e4ad3ff2554165e0b2a75dcbde07ff944228d6ff'}
        peer_ref = {'path': str(LAB / 'reports/CPU_fixture_future_eight_review.json'), 'sha256': 'b' * 64}
        review = {'kind': 'native_CURRENT_eight_async_v1_independent_source_review',
            'status': 'pass_CPU_source_scope_only', 'independent_review': True,
            'reviewed_packet': packet_ref, 'source_sha256': packet['source_sha256']}
        evidence = {'actual_component_readout': {'path': str(gate.READOUT), 'sha256': gate.READOUT_SHA},
            'actual_component_closed': gate.CLOSED, 'source_sha256': {}, 'whole_model_qualified': False}
        descriptor = {'profile': gate.PROFILE, 'source_packet': packet_ref, 'independent_review': peer_ref,
            'actual_component_readout': evidence['actual_component_readout'],
            'actual_component_closed': gate.CLOSED, 'allocator': gate.ALLOCATOR}
        pins = {**packet['source_sha256'], str(gate.PACKET.relative_to(gate.ROOT)): packet_ref['sha256'],
            str(Path(peer_ref['path']).relative_to(gate.ROOT)): peer_ref['sha256']}
        def read(spec):
            self.assertIn(spec, (packet_ref, peer_ref))
            return packet if spec == packet_ref else review
        with patch.object(gate, 'checked', side_effect=read), patch.object(gate, 'component_evidence', return_value=evidence), \
                patch.object(gate, 'sha', side_effect=lambda path: pins[str(Path(path).relative_to(gate.ROOT))]):
            result = gate.source_gate({'eight_async_execution': descriptor, 'source_sha256': pins})
            self.assertFalse(result['whole_model_qualified'])
            review['independent_review'] = False
            with self.assertRaises(ValueError): gate.source_gate({'eight_async_execution': descriptor}, require_pins=False)
            review['independent_review'] = True
            wrong = copy.deepcopy(descriptor); wrong['actual_component_closed']['sha256'] = 'c' * 64
            with self.assertRaises(ValueError): gate.source_gate({'eight_async_execution': wrong}, require_pins=False)


if __name__ == '__main__':
    unittest.main()
