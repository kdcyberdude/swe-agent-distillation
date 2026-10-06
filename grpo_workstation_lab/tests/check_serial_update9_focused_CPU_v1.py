import json
from pathlib import Path
import sys
import unittest

R = Path('/home/kd/Desktop/proj/gemma_swe')
sys.path.insert(0, str(R))
sys.path.insert(0, str(R/'grpo_workstation_lab/adapters'))
import torch
import qat_recomputed_serial_update_v9 as learner
import qat_bf16_recomputed_policy_v9 as factory
from grpo_workstation_lab.tests import test_qat_recomputed_serial_update_v4 as boundary

boundary.learner = learner
suite = unittest.TestSuite(boundary.CompetitionTrainingTests(name) for name in (
    'test_combined_boundary_passes_and_one_extra_token_rejects',
    'test_cli_rejects_64k_before_reading_inputs_or_loading_values'))
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful()
assert learner.factory is factory
assert learner._update.__globals__['factory'] is factory
assert learner.main.__globals__['update'] is learner.update
policy = factory.make_policy(learner.BASE)
assert all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters())
assert policy.lm_head.weight is policy.text_model.embed_tokens.weight
assert policy.config._attn_implementation == 'gemma_tiled_efficient_training_v8'
state = json.loads(learner.json.dumps({'rank_state_sha256':{}, 'applied_prepared_sha256':[]}))
assert (state['rank'],state['alpha'],state['base_model']) == (32,64,learner.BASE.name)
assert learner.CONTRACT['group_size'] == 6
assert not torch.cuda.is_initialized()
print(json.dumps({'CPU_boundary_controls_pass':True, 'actual_meta_factory_backend':policy.config._attn_implementation,
    'update_factory_binding_pass':True,'checkpoint_identity_serialization_pass':True,
    'K':6,'rank':32,'combined_ceiling':32768,'CUDA_initialized':False,'optimizer_steps':0}))

assert learner._update.__code__ is learner._previous.update.__code__
assert learner.backward_segment.__code__ is learner._previous.backward_segment.__code__
assert learner.save_adapter.__code__ is learner._previous.save_adapter.__code__
assert learner.verify_resume.__code__ is learner._previous.verify_resume.__code__
assert learner.restore_resume.__code__ is learner._previous.restore_resume.__code__
