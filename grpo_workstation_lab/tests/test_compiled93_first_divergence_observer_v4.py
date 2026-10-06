"""Reproduce the actual empty-RPC duplicate-save path without a GPU."""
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
import compiled93_first_divergence_observer_v4 as observer
import native_autoregressive_trace_provenance_v1 as provenance
import native_autoregressive_trace_namespace_v2 as namespace


class OneShotTests(unittest.TestCase):
    def exercise(self, directory, rank, collision=False, model_error=False):
        case = json.loads((LAB / 'configs/resume_policy_counterexample_probe_v1.json').read_text())['cases'][0]
        receipt = json.loads(next((LAB / 'experiments/RESUMTRACENATIVE5090V2/resident').glob(f'request-pp{rank}-*.json')).read_text())
        with patch.multiple(provenance.bridge, IDENT=provenance.bridge.IDENT, UNIT=provenance.bridge.UNIT,
                OUT=provenance.bridge.OUT, REQUEST_ID=provenance.bridge.REQUEST_ID):
            namespace.configure()
            witness = provenance.provenance(receipt, case['prompt'], case)
        native = receipt['native_request_id']
        batch = SimpleNamespace(req_ids=[native], positions=torch.tensor([12115]), num_tokens=1, num_tokens_after_padding=1)
        results = [object(), object()]
        calls = []
        class Runner:
            def load_model(self):
                return None
            def capture_model(self):
                return None
            def prepare_inputs(self, _scheduler):
                return batch
            def execute_model(self):
                calls.append(len(calls))
                if model_error:
                    raise RuntimeError('actual model error')
                return results[len(calls) - 1]
        gpu = ModuleType('vllm.v1.worker.gpu.model_runner'); gpu.GPUModelRunner = Runner
        distributed = ModuleType('vllm.distributed.parallel_state')
        distributed.get_pp_group = lambda: SimpleNamespace(rank_in_group=rank)
        config = json.loads((LAB / 'configs/compiled93_first_divergence_observer_v3.json').read_text())
        config.update(kind='compiled93_first_divergence_observer_config_v4', output_directory=directory, source_sha256={})
        path = Path(directory) / 'config.json'; path.write_text(json.dumps(config))
        tensor_path = Path(directory) / f'pp{rank}_actor_outlier_rows.pt'
        if collision:
            tensor_path.write_bytes(b'preserved_preexisting_artifact')
        scope = observer._scope
        scope.update(_DISABLED=False, _CONTEXT=None, _PENDING={}, _CAPTURE_BYTES=4,
            _COPIES={'fixture': {'metadata': {'physical_M': 1, 'family': 'marlin'}, 'tensor': torch.ones(1, 2, dtype=torch.bfloat16)}})
        runner = Runner(); runner._grpo_trace_provenance = {native: witness}
        with patch.dict(sys.modules, {gpu.__name__: gpu, distributed.__name__: distributed}), patch.dict(os.environ, {
                'GRPO_LAB_COMPILED_FIRST_DIVERGENCE_CONFIG_SHA256': observer.previous.base.ownership.sha(path),
                'INVOCATION_ID': 'CPU_actual_empty_RPC_fixture'}), patch.object(scope['ownership'], 'armed', return_value={}):
            observer.install(path)
            self.assertIs(runner.prepare_inputs(None), batch)
            if model_error:
                with self.assertRaisesRegex(RuntimeError, 'actual model error'):
                    runner.execute_model()
                self.assertFalse(scope['_DISABLED'])
                return
            self.assertIs(runner.execute_model(), results[0])
            first_bytes = tensor_path.read_bytes()
            # The actual failing run dispatched an empty scheduler RPC here:
            # original execute returned without a new prepare_inputs call.
            self.assertIs(runner.execute_model(), results[1])
            self.assertEqual(tensor_path.read_bytes(), first_bytes)
            self.assertEqual(calls, [0, 1])
            self.assertIsNone(scope['_CONTEXT'])
            self.assertTrue(scope['_DISABLED'])
            self.assertFalse(torch.cuda.is_initialized())

    def test_successful_one_shot_then_empty_RPC_preserves_original_results_and_bytes_on_all_PP(self):
        for rank in (0, 1, 2):
            with self.subTest(rank=rank), tempfile.TemporaryDirectory(prefix='first-div-v4-CPU-') as directory:
                self.exercise(directory, rank)
                self.assertFalse((Path(directory) / f'pp{rank}_first_divergence_failure.json').exists())
                receipt = json.loads((Path(directory) / f'pp{rank}_actor_outlier_rows.json').read_text())
                self.assertEqual(receipt['query_position'], 12115)
                self.assertEqual(receipt['physical_M'], 1)

    def test_preexisting_diagnostic_output_is_preserved_and_failure_is_honest(self):
        with tempfile.TemporaryDirectory(prefix='first-div-v4-CPU-') as directory:
            self.exercise(directory, 2, collision=True)
            failure = json.loads((Path(directory) / 'pp2_first_divergence_failure.json').read_text())
            self.assertEqual(failure['error_type'], 'FileExistsError')
            self.assertFalse(failure['trace_qualified'])
            self.assertFalse((Path(directory) / 'pp2_actor_outlier_rows.json').exists())

    def test_original_model_error_still_propagates(self):
        with tempfile.TemporaryDirectory(prefix='first-div-v4-CPU-') as directory:
            self.exercise(directory, 0, model_error=True)
            self.assertFalse((Path(directory) / 'pp0_first_divergence_failure.json').exists())


if __name__ == '__main__':
    unittest.main()
