"""CPU-only dynamic headers and completed tiny byte fixtures; no runtime reads."""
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
sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_actual_attention_graph_component_v1 as c


def fixture():
    owner = {'main_pid': 100, 'main_start_ticks': 200, 'invocation_id': 'a' * 32,
        'unit': 'fixture.service', 'control_group': '/fixture.service'}
    manifest = {'source_sha256': {'fixture': 'b' * 64}, 'component_contract': {'CPU_fixture': True}}
    started = {'optimizer_steps': 0, 'invocation_id': owner['invocation_id'], 'manifest_sha256': 'c' * 64,
        'source_sha256': manifest['source_sha256'], 'uuid': c.GPU5_UUID, 'contract': manifest['component_contract'],
        'worker_pid': 101, 'worker_start_ticks': 201, 'actual_compute_capability': [12, 0]}
    memory = {'cgroup': '/sys/fs/cgroup/fixture.service', 'max_bytes': 8 * 2**30, 'peak_bytes': 1024, 'current_bytes': 512}
    timing = {'seconds': .5, 'peak_allocated_bytes': 128, 'peak_reserved_bytes': 256, 'actual_owned_memory': memory}
    report = {**started, 'status': 'strict_component_pass', 'strict_component_pass': True,
        'runs': {phase: {'timing': copy.deepcopy(timing)} for phase in c.ORDER},
        'checks': {pair: {label: {'exact_equal': True, 'raw_bytes_exact': True} for label in c.LABELS} for pair in c.PAIRS},
        'setup': {'charged_separately': True, 'capture_first_API': copy.deepcopy(timing)},
        'input_sha256': {name: 'd' * 64 for name in ('Q', 'K', 'V', 'dy')},
        'different_value': {'seed': 32611, 'actual_replays': 1,
            'input_sha256': {name: 'e' * 64 for name in ('Q', 'K', 'V', 'dy')},
            'baseline_timing': copy.deepcopy(timing), 'graph_timing': copy.deepcopy(timing)},
        'actual_bound_execution_stream': {'device': 'cuda:0', 'cuda_stream': 0},
        'actual_owned_memory': memory, 'fullmodel_or_caller_or_32k_qualified': False,
        'end_to_end_50_percent_less_elapsed_verified': False}
    return owner, manifest, started, report


class CPU(unittest.TestCase):
    def setUp(self): self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')

    def test_actual_packet_dynamic_saved_owner_and_wrong_argv_refusal(self):
        out = LAB / 'experiments' / c.IDENT
        packet_path = LAB / 'reports/attention_inner_FW_VJP_graph_component_v1_CPU_candidate.json'
        config_path = LAB / 'configs/attention_inner_FW_VJP_graph_component_v1.json'
        original_load, original_sha = c.load, c.owned.sha
        manifest = original_load(config_path)
        manifest['source_sha256'].update({str(path.relative_to(c.ROOT)): original_sha(path) for path in (packet_path, config_path)})
        index = manifest['command'].index(str(c.ROOT / 'benchmarks/.venv/bin/torchrun'))
        allowed = [manifest['command'][index:], [str(c.ROOT / 'benchmarks/.venv/bin/python'), *manifest['command'][index:]]]
        owner = {'unit': manifest['unit'], 'main_pid': 100, 'main_start_ticks': 200, 'invocation_id': 'a' * 32,
            'control_group': '/' + manifest['unit'], 'cmdline': allowed[0], 'allowed_cmdlines': allowed}
        admission = {'root_authorized_once': True, 'manifest_sha256': 'c' * 64, 'CPU_candidate_sha256': c.PACKET_SHA, 'optimizer_steps': 0}
        def headers(path):
            return {'manifest.json': manifest, 'parent_owned_v1.json': owner, 'parent_admission_v1.json': admission}[path.name] if path.parent == out else original_load(path)
        with patch.object(c, 'load', side_effect=headers), patch.object(c.owned, 'sha', side_effect=lambda path: 'c' * 64 if path == out / 'manifest.json' else original_sha(path)):
            self.assertEqual(c.immutable_inputs('graph')[2]['main_start_ticks'], 200)
            owner['cmdline'] = ['wrong-owner']
            with self.assertRaisesRegex(RuntimeError, 'dynamic graph owner'): c.immutable_inputs('graph')

    def test_all_nested_outputs_replay_lifetime_strict_failure_and_runtime_failure(self):
        owner, manifest, started, report = fixture()
        args = ('graph', {'Result': 'success', 'ExecMainStatus': '0'}, started)
        self.assertTrue(c.classify(*args, report, manifest, owner, 'c' * 64)['strict_component_qualified'])
        report['checks']['first_result_after_different_value_replay']['dV']['raw_bytes_exact'] = False
        report.update(status='strict_component_failed', strict_component_pass=False)
        self.assertEqual(c.classify(*args, report, manifest, owner, 'c' * 64)['classification'], 'strict_byte_failure')
        self.assertFalse(c.classify('graph', {'Result': 'exit-code', 'ExecMainStatus': '1'}, started,
            {**started, 'traceback': 'CPU fixture'}, manifest, owner, 'c' * 64)['strict_component_qualified'])
        for mutate in (
                lambda row: row['checks']['different_value_replay'].pop('dK'),
                lambda row: row['different_value'].update(actual_replays=2),
                lambda row: row.update(worker_start_ticks=202),
                lambda row: row['runs']['graph']['timing'].update(peak_reserved_bytes=4 * 2**30 + 1),
                lambda row: row['actual_owned_memory'].update(peak_bytes=8 * 2**30 + 1)):
            wrong = copy.deepcopy(report); mutate(wrong)
            with self.assertRaises(RuntimeError): c.classify(*args, wrong, manifest, owner, 'c' * 64)

    def test_five_exact_tiny_raw_links_and_actual_clear_source_binding(self):
        _, _, _, report = fixture()
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            out = Path(directory)
            for phase in c.ORDER:
                path = out / (phase + '.safetensors'); path.write_bytes(b'tiny CPU raw fixture')
                report['runs'][phase]['raw_tensors'] = c.link(path)
            report['different_value']['raw_tensors'] = {}
            for phase in ('baseline', 'graph'):
                path = out / ('different_value_' + phase + '.safetensors'); path.write_bytes(b'other tiny CPU fixture')
                report['different_value']['raw_tensors'][phase] = c.link(path)
            clear = {**report, 'program_references_cleared': True, 'global_empty_cache_called': False,
                'driver_VRAM_reclaimed_claimed': False, 'retired_pool_reserved_bytes': 1024}
            path = out / 'graph_clear_v1.json'; path.write_text(json.dumps(clear)); report['clear'] = c.link(path)
            self.assertEqual(len(c.completed_links(out, report)), 5)
            path.write_text(json.dumps({**clear, 'worker_start_ticks': 202})); report['clear'] = c.link(path)
            with self.assertRaisesRegex(RuntimeError, 'owner/source mismatch'): c.completed_links(out, report)
            path.write_text(json.dumps(clear)); report['clear'] = c.link(path)
            (out / 'different_value_graph.safetensors').write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'different-value raw'): c.completed_links(out, report)

    def test_original_terminal_lease_globals_and_read_free_default(self):
        self.assertIs(c.close.__globals__['owned'], c.previous.owned)
        self.assertIs(c.close.__globals__['end_exact_lease'], c.previous.end_exact_lease)
        self.assertIs(c.close.__globals__['classify'], c.classify)
        self.assertIs(c.close.__globals__['immutable_inputs'], c.immutable_inputs)
        output = io.StringIO()
        with patch.object(sys, 'argv', ['CPU_dry']), patch.object(c, 'load', side_effect=AssertionError('No runtime read')), \
                patch.object(c.owned, 'Ops', side_effect=AssertionError('No resource query')), contextlib.redirect_stdout(output):
            c.main()
        self.assertTrue(json.loads(output.getvalue())['CPU_dry_only'])


if __name__ == '__main__': unittest.main()
