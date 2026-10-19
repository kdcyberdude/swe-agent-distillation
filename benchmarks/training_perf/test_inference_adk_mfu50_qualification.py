import copy
from pathlib import Path
import sys
import unittest

PREP=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation'
sys.path.insert(0,str(PREP))
from qualify_cast_mfu50 import requirements,UUIDS,PEAK_FLOPS
from inference_adk_sustained_quality_admission import configuration_signature


class Qualification(unittest.TestCase):
    def fixture(self):
        spec=dict(image_id='image',overrides=dict(port=123,context_length=32768),serving_gpu_uuids=UUIDS,
            pp_layer_partition=[12,12,8,9,7,12],model_config_sha256='config',weight_bytes=1,weight_mtime_ns=2,quality_admission_sha256='admission')
        quality=dict(original_cases=1501,required_original_correct_cases=1458,first_responses_observed=1501,
            independently_qualified_cases=1501,remaining_cases=0,qualified_original_correct_cases=1458,native_correct_candidate_incorrect=[],
            full_quality_qualified=True,full_corpus_complete=True,configuration_signatures=[configuration_signature(spec)])
        power=dict(min_power_coverage=1.);hardware=dict(all_six_DRAM_PCIe_coverage_passed=True)
        performance=dict(closed=True,receipt=dict(exit_code=0),completion_observer_qualified=True,
            fixed_window=dict(seconds=600,start_monotonic_ns=100,end_monotonic_ns=100+600*10**9),
            prefill_bounds=dict(prefill_FLOPs_lower=51*600*PEAK_FLOPS//100),prefill_only_MFU_lower_pct=51.,
            minute_windows=[dict(minute=i+1,bounds=dict(wall_seconds=60,prefill_FLOPs_lower=501*60*PEAK_FLOPS//1000),prefill_only_MFU_lower_pct=50.1,power_energy=power,hardware=hardware) for i in range(10)],
            all_fixed_windows_counter_power_coverage_passed=True,fixed_window_hardware=hardware,fixed_window_power_energy=power,
            model_step_completeness=dict(verified=True,all_scheduled_model_steps_completed=True,matched_response_ids=162,original_uncached_queries=162*31489),
            public_repeat_grades=[dict(public_grader_passed=True) for _ in range(162)],responses=162,whole_cold_model_seconds=750,
            whole_cold_model_power_energy=power,collector_closure=dict(exports_complete=True))
        return quality,performance,spec

    def test_complete_matched_quality_and_all_measured_windows_required(self):
        self.assertTrue(requirements(*self.fixture())['qualified'])

    def test_partial_quality_or_different_configuration_never_qualifies(self):
        for fault in ('partial','loss','configuration','GPU6'):
            q,p,s=copy.deepcopy(self.fixture())
            if fault=='partial':q.update(first_responses_observed=270,independently_qualified_cases=270,remaining_cases=1231,full_quality_qualified=False,full_corpus_complete=False)
            elif fault=='loss':q['native_correct_candidate_incorrect']=[dict(dataset='gsm8k',index=0)]
            elif fault=='configuration':q['configuration_signatures']=['other']
            else:s['serving_gpu_uuids'][-1]='GPU6'
            with self.subTest(fault=fault):self.assertFalse(requirements(q,p,s)['qualified'])

    def test_fifty_is_not_above_fifty_and_missing_coverage_or_minute_fails(self):
        for fault in ('fifty','fifty_roundup','minute_boundary','missing','counter','power','response','work'):
            q,p,s=copy.deepcopy(self.fixture())
            if fault=='fifty':p['prefill_only_MFU_lower_pct']=50.;p['prefill_bounds']['prefill_FLOPs_lower']=600*PEAK_FLOPS//2
            elif fault=='fifty_roundup':p['prefill_only_MFU_lower_pct']=50.00000000000001;p['prefill_bounds']['prefill_FLOPs_lower']=600*PEAK_FLOPS//2
            elif fault=='minute_boundary':p['minute_windows'][0]['prefill_only_MFU_lower_pct']=50.00000000000001;p['minute_windows'][0]['bounds']['prefill_FLOPs_lower']=60*PEAK_FLOPS//2
            elif fault=='missing':p['minute_windows'].pop()
            elif fault=='counter':p['fixed_window_hardware']['all_six_DRAM_PCIe_coverage_passed']=False
            elif fault=='power':p['fixed_window_power_energy']['min_power_coverage']=.99
            elif fault=='response':p['public_repeat_grades'][0]['public_grader_passed']=False
            elif fault=='work':p['model_step_completeness']['all_scheduled_model_steps_completed']=False
            with self.subTest(fault=fault):self.assertFalse(requirements(q,p,s)['qualified'])


if __name__=='__main__':unittest.main()
