"""Actual loaded metadata validation only, no Torch import/model execution."""
import json
from pathlib import Path
import sys
import unittest
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[4]
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
import native_export

class RawMetadata(unittest.TestCase):
    def test_actual_native_metadata_and_scalar_contract(self):
        path=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-native-state-control-native030-20261017-v2/worker/generation/state/state.json'
        rows=native_export.validate_raw_state(path)
        self.assertEqual(len(rows),621)
        self.assertEqual(rows['language_model.model.layers.0.self_attn.rotary_emb.cos_sin_cache']['shape'],[131072,256])
        self.assertEqual(rows['language_model.model.layers.4.self_attn.rotary_emb.cos_sin_cache']['shape'],[131072,512])
        self.assertEqual(rows['language_model.model.normalizer']['shape'],[])
        self.assertNotIn('torch',sys.modules)

if __name__=='__main__':unittest.main()
