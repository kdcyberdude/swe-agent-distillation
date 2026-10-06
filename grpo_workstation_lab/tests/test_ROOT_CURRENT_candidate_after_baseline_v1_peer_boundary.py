"""Truthful source status admission reaches the wait without any live action."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from grpo_workstation_lab.tests.test_ROOT_CURRENT_candidate_after_baseline_v1 import handoff


class Peer(unittest.TestCase):
    def test_CPU_parent_status_reaches_wait_and_wrong_status_refuses_first(self):
        for status in ('pass_CPU_source_scope_only', 'pass'):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'CPU_control.json'
                source = handoff.phases.link(Path(handoff.__file__))
                references = {key: {'fixture': key} for key in
                    ('independent_handoff_peer', 'candidate_parent_CPU_packet', 'candidate_parent_peer')}
                control = {'kind': 'ROOT_CURRENT_candidate_after_baseline_control_v1',
                    'handoff_source': source, 'candidate_parent': source, **references}
                path.write_text(json.dumps(control))
                values = {'independent_handoff_peer': {'independent_review': True,
                    'status': 'pass_CPU_source_scope_only', 'reviewed_source': source},
                    'candidate_parent_CPU_packet': {'source_sha256': {'CPU_fixture': 'a' * 64}},
                    'candidate_parent_peer': {'independent_review': True, 'status': status,
                        'reviewed_packet': references['candidate_parent_CPU_packet'],
                        'source_sha256': {'CPU_fixture': 'a' * 64}}}
                waiting = SimpleNamespace(exists=lambda: (_ for _ in ()).throw(RuntimeError('VALID_WAIT_REACHED')))
                with patch.object(handoff.phases, 'checked', side_effect=lambda ref: values[ref['fixture']]), \
                        patch.object(handoff, 'FAST', Path(folder) / 'uncreated_fast'), \
                        patch.object(handoff, 'COMPLETE', waiting), \
                        patch.object(handoff.phases, 'command_once') as launch:
                    expected = 'VALID_WAIT_REACHED' if status == 'pass_CPU_source_scope_only' else 'reviewed candidate parent'
                    with self.assertRaisesRegex(RuntimeError, expected): handoff.execute(path)
                    launch.assert_not_called()


if __name__ == '__main__': unittest.main()
