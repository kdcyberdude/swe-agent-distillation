"""CPU header/accounting fixtures only; no terminal, NVML or lease actions."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'tests')]
import root_close_actual_attention_graph_component_v2 as c
from test_root_close_actual_attention_graph_component_v1 import fixture


class CPU(unittest.TestCase):
    def setUp(self): self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')

    def test_real_packet_fresh_saved_owner_namespace_and_wrong_argv(self):
        out = LAB / 'experiments' / c.IDENT
        packet = LAB / 'reports/attention_inner_FW_VJP_graph_component_v2_CPU_candidate.json'
        config = LAB / 'configs/attention_inner_FW_VJP_graph_component_v2.json'
        old_load, old_sha = c.load, c.owned.sha
        manifest = old_load(config)
        manifest['source_sha256'].update({str(p.relative_to(c.ROOT)): old_sha(p) for p in (packet, config)})
        at = manifest['command'].index(str(c.ROOT / 'benchmarks/.venv/bin/torchrun'))
        allowed = [manifest['command'][at:], [str(c.ROOT / 'benchmarks/.venv/bin/python'), *manifest['command'][at:]]]
        owner = {'unit': manifest['unit'], 'main_pid': 100, 'main_start_ticks': 200,
            'invocation_id': 'a' * 32, 'control_group': '/' + manifest['unit'], 'cmdline': allowed[0], 'allowed_cmdlines': allowed}
        admission = {'root_authorized_once': True, 'manifest_sha256': 'c' * 64, 'CPU_candidate_sha256': c.PACKET_SHA, 'optimizer_steps': 0}
        def headers(path):
            return {'manifest.json': manifest, 'parent_owned_v1.json': owner, 'parent_admission_v1.json': admission}[path.name] if path.parent == out else old_load(path)
        with patch.object(c, 'load', side_effect=headers), patch.object(c.owned, 'sha', side_effect=lambda p: 'c' * 64 if p == out / 'manifest.json' else old_sha(p)):
            self.assertEqual(c.immutable_inputs('graph')[1]['resource_request']['ports'], [29815])
            owner['cmdline'] = ['wrong-owner']
            with self.assertRaises(RuntimeError): c.immutable_inputs('graph')

    def test_optional_accounting_absence_valid_failed_cap_and_owner_corruption(self):
        owner, manifest, started, _ = fixture()
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as temp:
            out = Path(temp)
            self.assertEqual(c.lifecycle_links(out), {})
            for name, row in (('manifest.json', manifest), ('parent_owned_v1.json', owner), ('rank_0_started.json', started)):
                (out / name).write_text(json.dumps(row))
            row = {**started, 'manifest_sha256': c.owned.sha(out / 'manifest.json'),
                'kind': 'attention_inner_graph_capture_accounting_v1',
                'stage': 'post_capture_synchronized_before_unchanged_budget_guard_and_cleanup',
                'retained_and_clone_cap_bytes': 256 * 2**20, 'raw_addresses_or_payloads': False,
                'static_stride_extent_bytes': 40620032, 'fresh_result_clone_bytes': 40620032,
                'private_pool': {'reserved_bytes': 200 * 2**20},
                'retained_plus_one_result_clone_bytes': 2 * 40620032 + 200 * 2**20, 'cap_would_pass': False}
            started['manifest_sha256'] = row['manifest_sha256']; (out / 'rank_0_started.json').write_text(json.dumps(started))
            path = out / 'graph_capture_accounting_v1.json'; path.write_text(json.dumps(row))
            self.assertEqual(c.lifecycle_links(out)[path.name], c.link(path))
            for field, value in (('worker_start_ticks', 202), ('retained_and_clone_cap_bytes', 512 * 2**20), ('cap_would_pass', True)):
                path.write_text(json.dumps({**row, field: value}))
                with self.assertRaises(RuntimeError): c.lifecycle_links(out)

    def test_original_outcome_and_lease_identity_and_read_free_main(self):
        self.assertIs(c.end_exact_lease, c.previous.end_exact_lease)
        self.assertEqual(c.classify.__code__, c.previous.classify.__code__)
        self.assertEqual(c.completed_links.__code__, c.previous.completed_links.__code__)
        self.assertIs(c.close.__globals__['lifecycle_links'], c.lifecycle_links)
        self.assertIs(c.close.__globals__['owned'], c.previous.owned)
        self.assertIs(c.main.__globals__['close'], c.close)
        output = io.StringIO()
        with patch.object(sys, 'argv', ['CPU_dry']), patch.object(c, 'load', side_effect=AssertionError('No runtime reads')), \
                patch.object(c.owned, 'Ops', side_effect=AssertionError('No resource queries')), contextlib.redirect_stdout(output): c.main()
        row = json.loads(output.getvalue()); self.assertEqual(row['id'], 'ATTENTIONINNERGRAPH5090V2'); self.assertEqual(row['packet_sha256'], c.PACKET_SHA)


if __name__ == '__main__': unittest.main()
