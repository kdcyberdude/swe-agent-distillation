"""Exercise the actual execute entry through the packet guard, without resources."""
import ast
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import single5090_native_policy_actor_parent_v3 as previous
import single5090_native_policy_actor_parent_v4 as actor

REVIEW = LAB / 'reports/PP1_three_actor_K6_v1_independent_source_review.json'


class StopAtResources(Exception):
    pass


class ActorEntryCheck(unittest.TestCase):
    def invoke(self, module, packet=None):
        seen = []
        with tempfile.TemporaryDirectory(prefix='PP1-main-CPU-only-') as directory:
            root = Path(directory)
            receipt = root / 'unused-CPU-receipt.json'
            receipt.write_text('{}\n')
            packet_path = module.PACKET
            if packet is not None:
                packet_path = root / 'packet.json'
                packet_path.write_text(json.dumps(packet))
            arguments = [str(Path(module.__file__)), '--execute', '--id', 'RESUMHEADPP1CPUENTRYV4',
                '--port', '29994', '--gpu', '0', '--packet-sha', module.sha(packet_path),
                '--capacity', str(receipt), '--capacity-sha', module.sha(receipt),
                '--model-receipt', str(receipt), '--model-receipt-sha', module.sha(receipt),
                '--independent-review', str(REVIEW), '--independent-review-sha', module.sha(REVIEW)]
            def build(*args):
                seen.append('build_CPU_stub')
                return {'source_sha256': {str(Path(module.__file__).relative_to(module.ROOT)):
                    module.sha(Path(module.__file__))}}
            def resources(manifests):
                seen.append('resource_boundary')
                self.assertEqual(manifests[0]['independent_launch_review'],
                    {'path': str(REVIEW), 'sha256': module.sha(REVIEW)})
                self.assertEqual(manifests[0]['source_sha256'][str(module.PACKET.relative_to(module.ROOT))],
                    module.sha(module.PACKET))
                raise StopAtResources('No GPU/HTTP/systemd/lease action permitted in this CPU fixture')
            with patch.object(sys, 'argv', arguments), patch.object(module, 'PACKET', packet_path), \
                    patch.object(module, 'build', build), \
                    patch.object(module.parent, 'resource_preflight', resources), \
                    patch.object(module.parent, 'launch', side_effect=AssertionError('Launch forbidden')):
                try:
                    module.main()
                except Exception as error:
                    return seen, error
        self.fail('Expected pre-resource packet refusal or exact resource sentinel')

    def test_actual_V3_execute_reproduces_eleven_packet_refusal(self):
        seen, error = self.invoke(previous)
        self.assertIs(type(error), AssertionError)
        self.assertEqual(seen, ['build_CPU_stub'])

    def test_actual_V4_execute_reaches_resources_with_original_review(self):
        seen, error = self.invoke(actor)
        self.assertIs(type(error), StopAtResources)
        self.assertEqual(seen, ['build_CPU_stub', 'resource_boundary'])

    def test_wrong_count_and_CUDA_initialized_refuse_before_resources(self):
        for count, initialized in [(8, False), (12, False), (11, True)]:
            with self.subTest(count=count, CUDA_initialized=initialized):
                seen, error = self.invoke(actor, {'CPU_checks_passed': count,
                    'CUDA_initialized': initialized, 'source_sha256': {}})
                self.assertIs(type(error), AssertionError)
                self.assertEqual(seen, ['build_CPU_stub'])

    def test_only_effective_main_packet_comparison_changes(self):
        expected = copy.deepcopy(previous._tree_v3)
        changed = 0
        for node in ast.walk(expected):
            if isinstance(node, ast.Compare) and ast.unparse(node) == "packet['CPU_checks_passed'] == 8":
                node.comparators[0] = ast.Constant(11); changed += 1
        self.assertEqual(changed, 1)
        self.assertEqual(ast.dump(expected, include_attributes=False),
            ast.dump(actor._tree_v4, include_attributes=False))
        self.assertIs(actor.PACKET, previous.PACKET)
        self.assertIs(actor.updated, previous.updated)
        for name in ('worker', '_actor_worker', 'build', 'source_pins'):
            self.assertIs(getattr(actor, name).__code__, getattr(previous, name).__code__)
            self.assertIs(getattr(actor, name).__globals__, actor.__dict__)
        self.assertIs(actor.main.__globals__, actor.__dict__)
        self.assertEqual(actor.gate.source_pins(), previous.gate.source_pins())
        pins = actor.source_pins()
        own = str(Path(actor.__file__).relative_to(actor.ROOT))
        self.assertEqual(pins[own], actor.sha(Path(actor.__file__)))
        self.assertTrue(all(pins.get(name) == digest for name, digest in actor.gate.source_pins().items()))


if __name__ == '__main__': unittest.main()
