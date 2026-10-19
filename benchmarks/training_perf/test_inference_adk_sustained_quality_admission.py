import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from inference_adk_sustained_quality_admission import configuration_signature,verify_quality_coverage


class QualityAdmission(unittest.TestCase):
    def fixture(self,root,complete=False):
        spec=dict(image_id='image',overrides=dict(port=123,context_length=32768),serving_gpu_uuids=list(range(6)),
            pp_layer_partition=[12,12,8,9,7,12],model_config_sha256='config',weight_bytes=1,weight_mtime_ns=2,quality_admission_sha256='admission')
        n=1501 if complete else 174
        proof=dict(original_cases=1501,required_original_correct_cases=1458,first_responses_observed=n,
            independently_qualified_cases=n,qualified_original_correct_cases=1458 if complete else 173,
            remaining_cases=1501-n,native_correct_candidate_incorrect=[],configuration_signatures=[configuration_signature(spec)],
            full_quality_qualified=complete,full_corpus_complete=complete)
        def write():
            path=root/'coverage.json';path.write_text(json.dumps(proof));spec.update(full_quality_coverage=str(path),full_quality_coverage_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        write();return spec,proof,write

    def test_partial_requires_explicit_diagnostic_and_never_becomes_full_quality(self):
        with tempfile.TemporaryDirectory() as name:
            spec,_,_=self.fixture(Path(name))
            with self.assertRaises(ValueError):verify_quality_coverage(spec)
            spec['provisional_sustained_diagnostic']=True
            self.assertFalse(verify_quality_coverage(spec)['full_quality_qualified'])
            spec['overrides']['port']=456
            self.assertFalse(verify_quality_coverage(spec)['full_quality_qualified'])

    def test_complete_requires_every_original_case_and_correct_obligation(self):
        with tempfile.TemporaryDirectory() as name:
            spec,proof,write=self.fixture(Path(name),True)
            self.assertTrue(verify_quality_coverage(spec)['full_quality_qualified'])
            proof['qualified_original_correct_cases']-=1;write()
            with self.assertRaises(ValueError):verify_quality_coverage(spec)

    def test_changed_configuration_loss_repeats_and_false_green_flags_are_rejected(self):
        for fault in ('model','loss','duplicates','green','missing'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as name:
                spec,proof,write=self.fixture(Path(name));spec['provisional_sustained_diagnostic']=True
                if fault=='model':spec['model_config_sha256']='other'
                elif fault=='loss':proof['native_correct_candidate_incorrect']=[dict(dataset='gsm8k',index=0)]
                elif fault=='duplicates':proof['first_responses_observed']+=1
                elif fault=='green':proof['full_quality_qualified']=True
                elif fault=='missing':proof['remaining_cases']-=1
                write()
                with self.assertRaises(ValueError):verify_quality_coverage(spec)


if __name__=='__main__':unittest.main()
