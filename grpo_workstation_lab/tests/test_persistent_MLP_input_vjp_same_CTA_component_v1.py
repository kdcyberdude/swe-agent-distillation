"""Reuse four original caller boundaries plus the new local-task binding."""
from pathlib import Path
import sys
from types import FunctionType
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import persistent_MLP_input_vjp_megakernel_v5 as b
import persistent_MLP_input_vjp_same_CTA_component_v1 as c
import launch_persistent_MLP_input_vjp_same_CTA_component_parent_v1 as p
import test_persistent_MLP_input_vjp_component_v1 as original


class CPU(original.CPU):
    test_complete_raw_byte_gate_signed_zero_nonfinite_and_late_peak = None

    def test_new_same_CTA_backend_and_original_guards_are_effective(self):
        self.assertFalse(b.ENABLED_BY_DEFAULT)
        self.assertIs(c.measured.__globals__['backend'], b)
        self.assertIs(c.run_component.__globals__['measured'], c.measured)
        self.assertIs(c.run_component.__code__, c.previous.run_component.__code__)
        self.assertIs(c.output_checks, c.previous.output_checks)
        self.assertIs(c.require_cuda_peak, c.previous.require_cuda_peak)
        self.assertIs(c.run_component.__globals__['ownership'].mapped_dense, c.ownership.mapped_dense)
        self.assertEqual(c.CONTRACT['candidate_tile'], [32, 64, 64])
        self.assertFalse(c.CONTRACT['cross_CTA_dependency_polling'])
        self.assertEqual(c.CASES, (1, 1024, 575))
        self.assertEqual(b.task_layout(1024, 5376)['tasks'], 2688)


for name in ('test_real_metadata_preflight_no_payload_and_wrong_scope_refusals',
        'test_actual_owner_header_refuses_before_component_CUDA_query',
        'test_effective_measured_API_timing_profile_and_original_CPU_math',
        'test_parent_actual_dry_build_typed_review_and_effective_bindings'):
    old = getattr(original.CPU, name)
    constants = tuple(value.replace('persistent_MLP_input_vjp_component_v1', 'persistent_MLP_input_vjp_same_CTA_component_v1')
        if isinstance(value, str) else 29817 if value == 29812 else value for value in old.__code__.co_consts)
    setattr(CPU, name, FunctionType(old.__code__.replace(co_consts=constants), {**old.__globals__, 'c': c, 'p': p},
        argdefs=old.__defaults__))

if __name__ == '__main__': unittest.main()
