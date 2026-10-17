import ast
from pathlib import Path
import unittest
from qwen_mtp_gdn_schema import select_request,validate_tensor_metadata


class ObserverSchemaTests(unittest.TestCase):
    def test_original_accepted_column_and_duplicate_destination_slots_preserved(self):
        out=select_request([0,5],[[20,21,20,23,24]],[3],actual_tokens=5,num_spec_decodes=1)
        self.assertEqual(out['original_source_slot'],20)
        self.assertEqual(out['selected_unique_state_slots'],[20,21,23,24])
        self.assertEqual(out['compact_state_slots'],[1,2,1,3,4])
        self.assertEqual(out['compact_source_slot'],1)
    def test_shortened_drafts_and_null_states_not_claimed_actualMTP5(self):
        self.assertIsNone(select_request([0,4],[[20,21,22,23,24]],[1],actual_tokens=4,num_spec_decodes=1))
        self.assertIsNone(select_request([0,5],[[0,21,22,23,24]],[1],actual_tokens=5,num_spec_decodes=1))
    def test_real_five_token_request_selected_from_mixed_dynamic_batch(self):
        out=select_request([0,3,8],[[10]*5,[20,21,22,23,24]],[1,5],actual_tokens=8,num_spec_decodes=2)
        self.assertEqual((out['request'],out['first'],out['last'],out['original_source_slot']),(1,3,8,24))
    def test_malformed_offsets_rejected(self):
        with self.assertRaises(ValueError):select_request([0,6],[[1]*5],[1],actual_tokens=5,num_spec_decodes=1)
    def test_native_FP32_and_postconv_shape_contract(self):
        rows={name:dict(shape=shape,dtype=dtype) for name,shape,dtype in [
            ('mixed_qkv',[5,10240],'torch.bfloat16'),('a',[5,48],'torch.bfloat16'),('b',[5,48],'torch.bfloat16'),
            ('output_gate',[5,6144],'torch.bfloat16'),('native_output',[5,6144],'torch.bfloat16'),('A_log',[48],'torch.float32'),
            ('before_state',[5,48,128,128],'torch.float32'),('after_state',[5,48,128,128],'torch.float32'),
            ('dt_bias',[48],'torch.bfloat16'),('norm_weight',[128],'torch.bfloat16')]}
        self.assertTrue(validate_tensor_metadata(rows));rows['before_state']['dtype']='torch.bfloat16'
        with self.assertRaises(ValueError):validate_tensor_metadata(rows)
    def test_observer_does_not_override_native_execute_or_sampling(self):
        tree=ast.parse((Path(__file__).parent/'worker.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
        methods={n.name for n in cls.body if isinstance(n,ast.FunctionDef)}
        self.assertEqual(methods,{'load_model','native_gdn_mtp_arm','native_gdn_mtp_take'})
        source=(Path(__file__).parent/'worker.py').read_text()
        self.assertIn('_forward_core_decode_spec_post_conv_fused_norm',source)
        self.assertNotIn('SamplingParams',source)


if __name__=='__main__':unittest.main()
