import copy
import unittest
from compare_state import compare


def report():
    return dict(identity=dict(uuid='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67', dtype='torch.bfloat16', quantization=None,
        context_length=32768, seed=42, enforce_eager=False, tensor_parallel=1, pipeline_parallel=1),
        tensors=[dict(kind='parameter', name='weight', dtype='torch.bfloat16', shape=[2], stride=[1], bytes=4, sha256='a'*64)],
        settings=dict(runtime=dict(use_v2_model_runner=True)), native_source_sha256={'runner':'b'*64},
        public_model_file_sha256={'config.json':'c'*64}, logical_input=dict(matching_slots=[dict(own_prompt_and_consumed_response_prefix_match=True)]))


class StateComparisonTests(unittest.TestCase):
    def test_equal_reports_are_diagnostic_only(self):
        a=report(); before=copy.deepcopy(a); result=compare(a,report())
        self.assertTrue(result['registered_tensor_values_and_representation_equal'])
        self.assertFalse(result['promoted']); self.assertEqual(a,before)

    def test_weight_difference_and_missing_tensor_remain_visible(self):
        b=report(); b['tensors'][0]['sha256']='d'*64
        self.assertEqual(compare(report(),b)['tensor_differences'][0]['changed_fields'],['sha256'])
        b['tensors'][0]['name']='other'
        self.assertEqual(compare(report(),b)['native_only'],['parameter:weight'])

    def test_runtime_and_source_differences_remain_visible(self):
        b=report(); b['settings']['runtime']['use_v2_model_runner']=False; b['native_source_sha256']['runner']='e'*64
        result=compare(report(),b)
        self.assertEqual(result['settings_differences'][0]['path'],'/runtime/use_v2_model_runner')
        self.assertEqual(len(result['native_source_differences']),1)

    def test_no_logical_match_is_not_silently_successful(self):
        b=report(); b['logical_input']['matching_slots']=[]
        self.assertFalse(compare(report(),b)['logical_buffers']['API']['any_consumed_prefix_matches'])

    def test_invalid_identity_or_duplicate_tensor_rejected(self):
        b=report(); b['identity']['quantization']='fp8'
        with self.assertRaises(ValueError):compare(report(),b)
        b=report(); b['tensors'].append(copy.deepcopy(b['tensors'][0]))
        with self.assertRaises(ValueError):compare(report(),b)


if __name__=='__main__':unittest.main()
