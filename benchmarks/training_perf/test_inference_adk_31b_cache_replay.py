import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import inference_adk_31b_cache_replay as replay


class Cache(unittest.TestCase):
    def fixture(self,root):
        directory=root/'seed';directory.mkdir();file=directory/'cache/vllm/kernel.best_config';file.parent.mkdir(parents=True);file.write_text(json.dumps(dict(XBLOCK=2,R0_BLOCK=256,num_warps=4,time_taken_ms=1)))
        receipt=root/'receipt.json';receipt.write_text(json.dumps(dict(timed_out=False,reason='completed')))
        manifest=dict(image_id='image',pp_layer_partition=[12,12,8,9,7,12],source_case='failed',closed_receipt=str(receipt),closed_receipt_sha256=replay.sha(receipt),files=[dict(relative='cache/vllm/kernel.best_config',bytes=file.stat().st_size,sha256=replay.sha(file))])
        path=directory/'manifest.json';path.write_text(json.dumps(manifest));spec=dict(image_id='image',pp_layer_partition=manifest['pp_layer_partition'],diagnostic_cache_seed=dict(directory=str(directory),manifest_sha256=replay.sha(path)))
        return spec,manifest,file

    def test_bound_complete_cache_and_changed_bytes_or_placement_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            spec,manifest,file=self.fixture(Path(d));cache,_=replay.cache_contract(spec);self.assertEqual(len(cache['files']),1)
            spec['pp_layer_partition']=[10]*6
            with self.assertRaises(ValueError):replay.cache_contract(spec)
            spec['pp_layer_partition']=manifest['pp_layer_partition'];file.write_text('changed')
            with self.assertRaises(ValueError):replay.cache_contract(spec)

    def test_timing_metadata_ignored_but_reduction_choice_change_is_not(self):
        a={'k':dict(R0_BLOCK=256,num_warps=4,time_taken_ms=1)};b={'k':dict(R0_BLOCK=256,num_warps=4,time_taken_ms=99)}
        self.assertEqual(replay.choices_from_records(a),replay.choices_from_records(b));b['k']['R0_BLOCK']=64
        self.assertNotEqual(replay.choices_from_records(a),replay.choices_from_records(b))

    def test_reject_retuned_cache_before_any_model_request(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);spec,manifest,file=self.fixture(root);cache,_=replay.cache_contract(spec);run=root/'run';run.mkdir()
            with patch.object(replay,'snapshot_choices',lambda *a:{'kernel.best_config':dict(R0_BLOCK=64)}),patch.object(replay.replay,'screen') as model:
                with self.assertRaises(ValueError):replay.screen([],{},run,None,clock=lambda:0,spec=spec,cache=cache,manifest=manifest)
                model.assert_not_called()


if __name__=='__main__':unittest.main()
