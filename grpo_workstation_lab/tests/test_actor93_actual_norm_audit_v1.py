import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB / 'adapters'))
import actor93_actual_norm_two_case_world3_4090_v1 as candidate
from actor93_actual_norm_audit_capture_v1 import ActualNormAudit
import qat_actor_native_marlin_linear_v1 as native


class ActualNormAuditCPUChecks(unittest.TestCase):
    def test_literal_source_and_meta_forward_parameter_identity_unchanged(self):
        proof = json.loads((LAB / 'reports/actual93_retained_casts_and_unweighted_V_source_CPU_v1.json').read_text())
        body = next(k['body_source'] for ar in proof['bound_artifact_variants'] for a in ar['artifacts']
            for k in a['kernels'] if k['name'] == 'triton_red_fused_rms_norm_0')
        frozen = ast.parse(body).body[0]; frozen.decorator_list = []
        extracted = ast.parse((LAB / 'adapters/actor93_norm_audit_literal5376_kernel_v1.py').read_text()).body[-1]
        extracted.decorator_list = []
        self.assertEqual(ast.dump(frozen, include_attributes=False), ast.dump(extracted, include_attributes=False))
        policy = candidate.factory19.make_policy(native.BASE)
        keys = tuple(policy.state_dict()); params = {n: id(p) for n, p in policy.named_parameters()}
        modules = {n: id(m) for n, m in policy.named_modules()}; forwards = {n: m.forward.__func__ for n, m in policy.named_modules()}
        controller = ActualNormAudit(); controller.install(policy)
        self.assertEqual(len(controller.handles), 421)
        self.assertEqual(keys, tuple(policy.state_dict()))
        self.assertEqual(params, {n: id(p) for n, p in policy.named_parameters()})
        self.assertEqual(modules, {n: id(m) for n, m in policy.named_modules()})
        self.assertEqual(forwards, {n: m.forward.__func__ for n, m in policy.named_modules()})
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()), 220)
        self.assertFalse(torch.cuda.is_initialized()); self.assertNotIn('actor93_norm_audit_literal5376_kernel_v1', sys.modules)

    def test_capture_returns_None_bounded_samples_and_exact_QKV_scope(self):
        def reference(x, weight, configuration, stem):
            if stem.endswith('v_norm'): self.assertIsNone(weight)
            value = x.clone(); value.reshape(-1)[0] += 1; return value
        controller = ActualNormAudit(reference)
        case = {'segment_index': 0, 'prompt': [2] * 2, 'generated': [3] * 3}
        controller.begin(case)
        x = torch.ones(1, 5, 5376, dtype=torch.bfloat16); original = x.clone()
        module = SimpleNamespace(weight=torch.ones(5376, dtype=torch.bfloat16), with_scale=True)
        result = controller.capture('layers.0.input_layernorm', module, (x,), original)
        self.assertIsNone(result); self.assertTrue(torch.equal(original, x))
        self.assertEqual(len(controller.saved), 2); self.assertLess(controller.saved_bytes, 64 * 1024**2)
        self.assertTrue(all(not record['exact_equal'] and record['changed_values'] == 1
            for record in controller.records[0]['comparisons']))
        q = torch.ones(1, 5, 32, 256, dtype=torch.bfloat16)
        controller.capture('layers.0.self_attn.q_norm', SimpleNamespace(weight=torch.ones(256, dtype=torch.bfloat16), with_scale=True), (q,), q)
        self.assertTrue(controller.records[-1]['reference_available'])
        self.assertEqual(controller.records[-1]['comparisons'][0]['configuration']['R0_BLOCK'], 256)
        self.assertEqual(controller.records[-1]['comparisons'][0]['changed_values'], 1)
        v = torch.ones(1, 5, 4, 512, dtype=torch.bfloat16)
        controller.capture('layers.5.self_attn.v_norm', SimpleNamespace(with_scale=False), (v,), v)
        self.assertNotIn('weight', controller.saved[-1])
        self.assertEqual(controller.records[-1]['comparisons'][0]['configuration']['num_warps'], 8)
        self.assertFalse(any(record['endpoint_values_changed'] for record in controller.records))
        with self.assertRaisesRegex(RuntimeError, '421'): controller.finish()
        self.assertEqual(candidate.ARMS, ((candidate.PHASE, True),))
        self.assertIn('begin_norm_case', candidate.run.__code__.co_names)
        self.assertIn('finish_norm_case', candidate.run.__code__.co_names)
        self.assertIn('publish_norm_capture', candidate.run.__code__.co_names)
        self.assertIn('selected_logprobs', candidate.run.__code__.co_names)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
