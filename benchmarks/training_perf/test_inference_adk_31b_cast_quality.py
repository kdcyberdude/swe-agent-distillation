import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import inference_adk_31b_cast_quality as controller
from test_inference_adk_31b_cast_policy_prefix import rows


class QualityShard(unittest.TestCase):
    def run_case(self, root, fault=None):
        cases = [('gsm8k', i) for i in range(4)]; inputs = {k: [100+k[1], 200] for k in cases}
        stock = {k: dict(token_ids=[1], text='####42') for k in cases}; scores = {k: k[1] != 1 for k in cases}
        data = dict(gsm8k=[dict(answer='####42')]*4); calls = []
        spec = dict(shard_number=0, pp_layer_partition=[], serving_gpu_uuids=['leased'])
        if fault=='extended':spec.update(quality_deadline_seconds=980,quality_counter_lifetime_seconds=1100)
        def post(port, route, payload):
            if route == 'collective_rpc':
                return dict(results=rows())
            index = payload['prompt'][0]-100; calls.append(index)
            self.assertEqual(payload, dict(model='fixture', prompt=inputs['gsm8k', index], add_special_tokens=False,
                temperature=0., seed=42, max_tokens=512, return_token_ids=True))
            mode = json.loads((root/'request_pipeline_mode.json').read_text())
            with (root/'request_pipeline_steps.jsonl').open('a') as stream:
                stream.write(json.dumps(mode | dict(total_tokens=2, scheduled={'r': 2}, pipeline_batches=7))+'\n')
            lost = fault == 'loss' and index == 2
            return dict(choices=[dict(index=0, token_ids=[2] if lost else [1], text='####0' if lost else '####42', finish_reason='stop')],
                usage=dict(prompt_tokens=2, completion_tokens=1, prompt_tokens_details=dict(cached_tokens=int(fault == 'cached'))))
        clock = iter((0, 0, 561, 562, 563)).__next__ if fault == 'deadline' else iter((0,0,561,981,982,983)).__next__ if fault=='extended' else time.monotonic
        with patch.object(controller, 'post', post), patch.object(controller, 'urlopen', return_value=io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n')) as metric, patch.object(controller.policy.base.replay.diagnostic.canary.target.partition, 'verify_placement'), patch.object(controller.policy.base.replay.diagnostic.canary.target.partition.original.pipeline.b1,'actual_workers',return_value=[]), patch.object(controller, 'wait_for_board_tail', return_value=dict(all_devices_bracketed=True)):
            metric.side_effect = lambda *a, **kw: io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n')
            if fault == 'cached':
                with self.assertRaises(ValueError):
                    controller.screen([], dict(port=0, model='fixture'), root, None, clock=clock, spec=spec, context=(data, inputs, stock, scores, cases))
                self.assertEqual(calls, [0]); self.assertTrue((root/'quality_shard/responses.jsonl').exists()); return
            result = controller.screen([], dict(port=0, model='fixture'), root, None, clock=clock, spec=spec, context=(data, inputs, stock, scores, cases))
        self.assertFalse(result['full_quality_qualified']); self.assertFalse(result['sustained_50pct_qualified'])
        if fault == 'loss':
            self.assertEqual(calls, [0, 1, 2]); self.assertFalse(result['shard_no_loss']); self.assertEqual(result['native_correct_candidate_incorrect'], [dict(dataset='gsm8k', index=2)])
        elif fault == 'deadline':
            self.assertEqual(calls, [0]); self.assertTrue(result['budget_exhausted']); self.assertFalse(result['all_selected_cases_completed'])
        elif fault=='extended':
            self.assertEqual(calls,[0,1]);self.assertTrue(result['budget_exhausted']);self.assertEqual(result['quality_deadline_seconds'],980)
            self.assertEqual(result['quality_counter_lifetime_seconds'],1100);self.assertFalse(result['all_selected_cases_completed'])
        else:
            self.assertEqual(calls, [0, 1, 2, 3]); self.assertTrue(result['shard_no_loss']); self.assertTrue(result['all_selected_cases_completed'])
            self.assertFalse(result['actual_full1K_batches_observed']); self.assertEqual(result['maximum_actual_scheduled_tokens'], 2)
        self.assertTrue((root/'quality_shard/after.json').exists())
        self.assertTrue((root/'quality_shard/actual_workers.json').exists())

    def test_complete_short_prompt_shard_includes_original_wrong_case_without_false_loss(self):
        with tempfile.TemporaryDirectory() as name:
            self.run_case(Path(name))

    def test_new_original_correct_loss_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            self.run_case(Path(name), 'loss')

    def test_deadline_preserves_first_responses_without_claiming_complete_coverage(self):
        with tempfile.TemporaryDirectory() as name:
            self.run_case(Path(name), 'deadline')

    def test_extended_deadline_admits_beyond560_and_stops_at980_without_padding(self):
        with tempfile.TemporaryDirectory() as name:self.run_case(Path(name),'extended')

    def test_unreviewed_deadline_counter_combinations_rejected(self):
        for pair in ((560,1100),(980,660),(1000,1100),(True,660)):
            with self.subTest(pair=pair),self.assertRaises(ValueError):
                controller.quality_timing(dict(quality_deadline_seconds=pair[0],quality_counter_lifetime_seconds=pair[1]))

    def test_cached_response_stops_and_is_retained(self):
        with tempfile.TemporaryDirectory() as name:
            self.run_case(Path(name), 'cached')

    def test_whole_job_sampler_closes_when_initial_observation_fails(self):
        from gpu_queue import UUIDS
        with tempfile.TemporaryDirectory() as name, patch.dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(UUIDS)), patch.object(controller, 'context', return_value=(None, None)), patch.object(controller, 'Sampler') as sampler, patch.object(controller, 'first_samples', side_effect=TimeoutError('no first sample')), patch.object(controller, 'wait_for_board_tail', side_effect=TimeoutError('no tail sample')):
            root = Path(name)
            with self.assertRaises(TimeoutError):
                controller.run(SimpleNamespace(output=root/'worker'), {})
            sampler.return_value.close.assert_called_once()
            result = json.loads((root/'whole_job_window.json').read_text()); self.assertIsNone(result['start_monotonic'])

    def test_initial_sampler_file_may_appear_after_thread_start(self):
        with tempfile.TemporaryDirectory() as name, patch.object(controller, 'wait_for_board_tail', return_value=dict(all_devices_bracketed=True)) as wait:
            path = Path(name)/'boards.csv'
            def create():
                time.sleep(.02); path.write_text('header\n')
            thread = threading.Thread(target=create); thread.start()
            try:
                self.assertEqual(controller.first_samples(path, ['leased']), dict(all_devices_bracketed=True))
                self.assertTrue(path.exists()); wait.assert_called_once()
            finally:
                thread.join()


if __name__ == '__main__':
    unittest.main()
