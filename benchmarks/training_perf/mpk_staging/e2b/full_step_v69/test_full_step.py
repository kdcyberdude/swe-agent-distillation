"""CPU control-preservation, observation lifetime and original sampling checks."""
import ast
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from native_extension import FullStepExport
from onepass import OnePassStep
from state_controller import validate_controls
import copy
import json

HERE = Path(__file__).resolve().parent
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')


class Tests(unittest.TestCase):
    def controls(self):
        rec=HERE.parents[4]/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
        expected=[json.loads(line) for line in (rec/'e2b_native_previous_copy_v45/generation/outputs.jsonl').read_text().splitlines()]
        actual=[json.loads(line) for line in (rec/'e2b_full_step_v56/generation/outputs.jsonl').read_text().splitlines()]
        return actual,expected

    def test_actual_batch_variation_is_diagnostic_with_exact_serial_controls(self):
        actual,expected=self.controls()
        result=validate_controls(actual,expected)
        self.assertTrue(result['serial_controls_exact'])
        self.assertFalse(result['all_nine_exact'])
        self.assertEqual(sum(bool(row['changed_output_fields']) for row in result['responses']),3)

    def test_serial_variation_is_recorded_and_changed_batch_prompt_rejected(self):
        actual,expected=self.controls()
        serial=copy.deepcopy(actual);serial[-1]['token_ids'][0]+=1
        self.assertFalse(validate_controls(serial,expected)['serial_controls_exact'])
        batch=copy.deepcopy(actual);batch[0]['actual_prompt_token_ids'][0]+=1
        with self.assertRaisesRegex(ValueError,'request differs'):
            validate_controls(batch,expected)

    def test_stock_worker_and_original_native_state_probe_are_preserved(self):
        source=(HERE/'state_controller.py').read_text()
        tree=ast.parse(source)
        changed=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Assign):
                for target in node.targets:
                    if isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name) and target.value.id=='config':
                        changed.append(ast.literal_eval(target.slice))
        self.assertEqual(changed,['worker_extension_cls'])
        self.assertNotIn('boundary_arm',source)
        self.assertNotIn('boundary_take',source)
        for name in ('inference_e2b_native_identity.py','inference_e2b_native_state.py'):
            self.assertEqual((HERE/name).read_bytes(),(HERE.parent/'native_previous_copy_v45'/name).read_bytes())

    def test_head_observation_preserves_output_and_restores_original_method(self):
        output = torch.tensor([[1., 2.]], dtype=torch.bfloat16)
        head = SimpleNamespace(compute_logits=lambda value: output)
        original = head.compute_logits
        worker = FullStepExport()
        worker.get_model = lambda: SimpleNamespace(language_model=head, _suppress_token_ids=[17])
        worker.e2b_head_arm()
        self.assertIs(head.compute_logits(object()), output)
        self.assertIs(head.compute_logits(object()), output)
        with patch.object(torch.cuda, 'synchronize', lambda: None):
            result = worker.e2b_head_take()
        self.assertIs(head.compute_logits, original)
        self.assertEqual(result['suppressed_token_ids'], (17,))
        output.zero_()
        self.assertTrue(torch.equal(result['logits'][0], torch.tensor([[1., 2.]], dtype=torch.bfloat16)))

    def test_partial_head_capture_restores_on_rejection(self):
        head = SimpleNamespace(compute_logits=lambda value: torch.ones((1, 2), dtype=torch.bfloat16))
        original = head.compute_logits
        worker = FullStepExport()
        worker.get_model = lambda: SimpleNamespace(language_model=head)
        worker.e2b_head_arm()
        head.compute_logits(object())
        with self.assertRaisesRegex(ValueError, 'Both native cap2'):
            worker.e2b_head_take()
        self.assertIs(head.compute_logits, original)

    def test_native_none_suppression_means_empty_mask(self):
        head=SimpleNamespace(compute_logits=lambda value: torch.ones((1,2),dtype=torch.bfloat16))
        original=head.compute_logits
        worker=FullStepExport()
        worker.get_model=lambda:SimpleNamespace(language_model=head,_suppress_token_ids=None)
        worker.e2b_head_arm()
        head.compute_logits(object());head.compute_logits(object())
        with patch.object(torch.cuda,'synchronize',lambda:None):
            result=worker.e2b_head_take()
        self.assertEqual(result['suppressed_token_ids'],())
        self.assertIs(head.compute_logits,original)

    def test_actual_step_preserves_unmasked_snapshot_and_applies_native_suppression(self):
        with tempfile.TemporaryDirectory(dir=ART) as directory:
            step = OnePassStep.__new__(OnePassStep)
            step.closed = False
            step.expected_position = 112
            step.token = torch.zeros(1, dtype=torch.int64)
            step.position = torch.zeros(1, dtype=torch.int64)
            step.logits = torch.zeros((1, 262144), dtype=torch.bfloat16)
            step.suppressed = torch.tensor([17], dtype=torch.int64)
            step.traced = False
            step.runtime = SimpleNamespace(profiler_tensor=object())
            step.stream = SimpleNamespace(synchronize=lambda: None)
            def execute():
                step.logits[0, 17] = 100.
                step.logits[0, 23] = 99.
            step.bundle = SimpleNamespace(stream=step.stream, spec=dict(trace_name=str(Path(directory) / 'trace'), output_dir=directory),
                prepare_trace=lambda name: None, run_onepass=execute)
            step.bridge = SimpleNamespace(decode_step=lambda token, position, callback: callback(token, 112, position, step.stream), accept=lambda token: None)
            with patch.object(torch.cuda, 'stream', lambda stream: nullcontext()):
                result = step(4, 112)
            self.assertEqual(result, 23)
            self.assertTrue(torch.isfinite(step.first_step_logits).all())
            self.assertEqual(step.first_step_logits[0, 17].item(), 100.)
            self.assertEqual(step.logits[0, 17].item(), -float('inf'))
            self.assertEqual(step.expected_position, 113)


if __name__ == '__main__':
    unittest.main()
