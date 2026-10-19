import copy
from pathlib import Path
import unittest

import inference_adk_31b_singleton_fit as controller


class CastPrefix(unittest.TestCase):
    def test_observed_policy_must_match_before_requests(self):
        spec = dict(gpu_uuid='leased', emulate_precision_casts=True)
        row = dict(GPU_UUID='leased', parallel=[1, 1, 1], start_layer=0, end_layer=60, actual_layer_indices=list(range(60)),
                   full_attention_indices=list(range(5, 60, 6)), model_dtype='torch.bfloat16', KV_dtype='auto', max_model_len=32768,
                   max_num_seqs=1, max_num_batched_tokens=2048, gpu_memory_utilization=.9, use_v2_model_runner=True,
                   async_scheduling=True, max_concurrent_batches=2, tied_head_embedding_weight=True,
                   compiler_policy=dict(deterministic=False, batch_invariant=False, vllm_batch_invariant=False, emulate_precision_casts=True))
        self.assertEqual(controller.verify_witness(dict(results=[row]), spec), row)
        wrong = copy.deepcopy(row); wrong['compiler_policy']['emulate_precision_casts'] = False
        with self.assertRaises(ValueError):
            controller.verify_witness(dict(results=[wrong]), spec)

    def test_complete_launch_explicitly_sets_native_flag(self):
        spec = dict(container='fixture', gpu_uuid='leased', port=123, model='/model', bundle='/bundle', image='fixture', server_command=['python', 'serve'])
        baseline = controller.docker_command(spec, Path('/work'))
        changed = controller.docker_command(spec | dict(emulate_precision_casts=True), Path('/work'))
        marker = changed.index('TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1')
        self.assertEqual(changed[marker-1], '-e')
        self.assertEqual(changed[:marker-1]+changed[marker+1:], baseline)


if __name__ == '__main__':
    unittest.main()
