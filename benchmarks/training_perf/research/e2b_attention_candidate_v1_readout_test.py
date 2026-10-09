"""Stdlib-only runtime evidence negatives; no torch import while SFT is active."""
import copy
import unittest
from e2b_attention_candidate_v1_readout import validate_runtime, compare_report


class Tests(unittest.TestCase):
    def good(self):
        return {'status':'component_assessed','physical_gpu':2,'UUID':'testuuid','SM':[8,9],
            'precision_restored':True,'full_model_loaded':False,'performance_claim':False,
            'density_gate_changed':False,'peak_reserved_bytes':1024,
            'variants':{'FP32_eager':{'status':'assessed','precision_flags':[False]*4,'actual_kernels':['gemm']},
                'optimized_SDPA':{'status':'assessed','precision_flags':[False]*4,'actual_kernels':['flash_fwd','flash_bwd']}}}

    def test_good_and_unavailable_optimized_supported_as_unavailable(self):
        good=self.good();validate_runtime(good,2,'testuuid')
        good['variants']['optimized_SDPA'].update(status='unavailable',error='unsupportedhead256')
        validate_runtime(good,2,'testuuid')

    def test_wrong_SM_flags_caps_restore_or_silent_math_fallback_rejected(self):
        for mutate in (lambda d:d.update(SM=[12,0]), lambda d:d.update(precision_restored=False),
                lambda d:d.update(peak_reserved_bytes=3*2**30),
                lambda d:d['variants']['FP32_eager'].update(precision_flags=[True]*4),
                lambda d:d['variants']['optimized_SDPA'].update(actual_kernels=['gemm','softmax'])):
            bad=copy.deepcopy(self.good());mutate(bad)
            with self.assertRaises(AssertionError):validate_runtime(bad,2,'testuuid')

    def test_changed_accuracy_flags_and_meaningful_float_delta_rejected(self):
        compare_report({'passed':False,'error':.003},{'passed':False,'error':.003+1e-16})
        with self.assertRaises(AssertionError):compare_report({'passed':False},{'passed':True})
        with self.assertRaises(AssertionError):compare_report({'error':.003},{'error':.0031})


if __name__=='__main__':unittest.main()
