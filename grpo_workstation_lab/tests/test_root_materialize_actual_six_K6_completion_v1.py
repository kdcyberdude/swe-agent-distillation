"""Metadata-only checks; no original gate, tensors, GPU or serving calls."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('actual_six_completion_CPU',LAB/'orchestration/root_materialize_actual_six_K6_completion_v1.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)


class CPU(unittest.TestCase):
    def setUp(self):self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'')

    def test_actual_earned_metadata_recipe_and_zero_payload_read(self):
        old=Path.read_bytes; seen=[]
        def bounded(path):
            self.assertNotIn(path.suffix,('.pt','.safetensors','.bf16'))
            seen.append(str(path));return old(path)
        with patch.object(Path,'read_bytes',bounded):row=c.construct()
        self.assertEqual(row,json.loads(c.OUTPUT.read_text()))
        recipe=c.load(c.LAB/c.INPUTS['recipe'][0]);earned=c.load(c.LAB/c.INPUTS['earned'][0])
        self.assertEqual(row['groups'][:5],recipe['future_original_completion_receipt_template']['groups'][:5])
        self.assertEqual(row['final_resume'],earned['final_fresh_resume'])
        self.assertEqual((len(row['groups']),row['training_iterations_completed'],row['verified_optimizer_updates']),(6,6,6))
        self.assertEqual(row['groups'][5]['post_iteration_export'],{'path':str(c.LAB/c.INPUTS['config'][0]),'sha256':c.INPUTS['config'][1]})
        self.assertFalse(row['original_completion_gate_executed_by_materializer'])
        self.assertFalse(row['half_elapsed_verified']);self.assertFalse(row['paired_quality_claim'])
        self.assertTrue(seen);self.assertTrue(all(Path(path).suffix in ('.json','.py') for path in seen))

    def test_read_free_default_dry_wrong_hash_policy_and_consumed_prefix_refused(self):
        output=io.StringIO()
        with patch.object(c,'construct',side_effect=AssertionError('dry read inputs')), \
                patch.object(sys,'argv',['CPU_default_dry']),contextlib.redirect_stdout(output):c.main()
        self.assertTrue(json.loads(output.getvalue())['CPU_dry_only'])
        with patch.object(c,'sha',return_value='0'*64):
            with self.assertRaisesRegex(RuntimeError,'Exact ROOT-earned metadata'):c.construct()
        old=c.load
        for target,change in ((c.LAB/c.INPUTS['config'][0],lambda row:{**row,'policy_version':'base'}),
                (c.LAB/'experiments/RESUMNATIVEK6UPDATE6/updated/training_state.json',
                    lambda row:{**row,'applied_prepared_sha256':row['applied_prepared_sha256'][:-1]})):
            def wrong(path):
                row=old(path);return change(row) if path==target else row
            with patch.object(c,'load',side_effect=wrong):
                with self.assertRaises(RuntimeError):c.construct()


if __name__=='__main__':unittest.main()
