"""Actual all-PP provenance integration and native-result failure isolation."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import torch
import compiled93_first_divergence_observer_v3 as v3
import native_autoregressive_trace_provenance_v1 as provenance
import native_autoregressive_trace_namespace_v2 as namespace
from test_compiled93_first_divergence_observer_v1 import TraceTests
from test_compiled93_first_divergence_observer_v2 import V2Tests


class V3IntegrationTests(unittest.TestCase):
    def fixture(self, directory, rank, missing_origin=False, model_error=False):
        case = json.loads((LAB / 'configs/resume_policy_counterexample_probe_v1.json').read_text())['cases'][0]
        # Use the exact actual V5 rank receipts from the failed run, then call
        # the actual unchanged provenance function used by the successor.
        receipt_path = next((LAB / 'experiments/RESUMTRACENATIVE5090V1/resident').glob(f'request-pp{rank}-*.json'))
        receipt = json.loads(receipt_path.read_text())
        # Preserve the saved receipt fields; only derive the NEW request namespace.
        receipt['native_request_id'] = receipt['native_request_id'].replace('resumtrace-native35-v1', 'resumtrace-native35-v2', 1)
        with patch.multiple(provenance.bridge, IDENT=provenance.bridge.IDENT,
                UNIT=provenance.bridge.UNIT, OUT=provenance.bridge.OUT, REQUEST_ID=provenance.bridge.REQUEST_ID):
            namespace.configure()
            witness = provenance.provenance(receipt, case['prompt'], case)
        self.assertNotIn('density_basis', witness)
        if missing_origin:
            witness.pop('trace_origin')
        native = receipt['native_request_id']
        batch = SimpleNamespace(req_ids=[native], positions=torch.tensor([12115]),
            num_tokens=1, num_tokens_after_padding=1)
        sentinel = object()
        class Runner:
            def load_model(self):
                return sentinel
            def prepare_inputs(self, _scheduler):
                return batch
            def execute_model(self):
                if model_error:
                    raise RuntimeError('actual model failure fixture')
                return sentinel
            def capture_model(self):
                return sentinel
        runner = Runner()
        runner._grpo_trace_provenance = {native: witness}
        runner._grpo_v2_requests = {'PP_last_only_untouched': sentinel}
        gpu = ModuleType('vllm.v1.worker.gpu.model_runner')
        gpu.GPUModelRunner = Runner
        distributed = ModuleType('vllm.distributed.parallel_state')
        distributed.get_pp_group = lambda: SimpleNamespace(rank_in_group=rank)
        config = json.loads((LAB / 'configs/compiled93_first_divergence_observer_v2.json').read_text())
        config.update(kind='compiled93_first_divergence_observer_config_v3',
            output_directory=directory, source_sha256={})
        path = Path(directory) / 'config.json'
        path.write_text(json.dumps(config))
        scope = v3._scope
        scope.update(_DISABLED=False, _CONTEXT=None, _PENDING={}, _COPIES={})
        modules = {gpu.__name__: gpu, distributed.__name__: distributed}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {
            'GRPO_LAB_COMPILED_FIRST_DIVERGENCE_CONFIG_SHA256': v3.base.ownership.sha(path),
            'INVOCATION_ID': 'CPU_actual_provenance_fixture'}), patch.object(scope['ownership'], 'armed', return_value={'actual_CPU_fixture': True}):
            v3.install(path)
            self.assertIs(runner.prepare_inputs(None), batch)
            self.assertEqual(runner._grpo_v2_requests, {'PP_last_only_untouched': sentinel})
            context = dict(scope['_CONTEXT']) if scope['_CONTEXT'] is not None else None
            if model_error:
                with self.assertRaisesRegex(RuntimeError, 'actual model failure fixture'):
                    runner.execute_model()
            else:
                self.assertIs(runner.execute_model(), sentinel)
        self.assertFalse(torch.cuda.is_initialized())
        return context, scope['_DISABLED']

    def test_actual_all_PP_provenance_prepares_target_and_missing_rows_preserve_native_result(self):
        for rank in (0, 1, 2):
            with self.subTest(rank=rank), tempfile.TemporaryDirectory(prefix='first-div-v3-CPU-') as directory:
                context, disabled = self.fixture(directory, rank)
                self.assertEqual(context['pp_rank'], rank)
                self.assertEqual(context['physical_M'], 1)
                self.assertEqual(context['selected_batch_row'], 0)
                self.assertTrue(context['actual_V5_native_request_receipt_observed'])
                self.assertFalse(context['this_is_per_rank_sampling_evidence'])
                self.assertIn('root_declared_exact_T', context['trace_origin'])
                self.assertTrue(disabled)
                failure = json.loads((Path(directory) / f'pp{rank}_first_divergence_failure.json').read_text())
                self.assertEqual(failure['phase'], 'execute')
                self.assertFalse(failure['trace_qualified'])

    def test_missing_metadata_disables_only_observer_after_prepare_returns(self):
        with tempfile.TemporaryDirectory(prefix='first-div-v3-CPU-') as directory:
            context, disabled = self.fixture(directory, 0, missing_origin=True)
            self.assertIsNone(context)
            self.assertTrue(disabled)
            failure = json.loads((Path(directory) / 'pp0_first_divergence_failure.json').read_text())
            self.assertEqual(failure['phase'], 'prepare')
            self.assertEqual(failure['error_type'], 'KeyError')

    def test_actual_model_exception_propagates(self):
        with tempfile.TemporaryDirectory(prefix='first-div-v3-CPU-') as directory:
            _, disabled = self.fixture(directory, 2, model_error=True)
            self.assertFalse(disabled)
            self.assertFalse((Path(directory) / 'pp2_first_divergence_failure.json').exists())


if __name__ == '__main__':
    unittest.main()
