"""CPU-only audit contract checks, independent of artifact disk availability."""
import copy
from pathlib import Path
import runpy
import unittest

MODULE=runpy.run_path(str(Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation/audit_projection_batch.py'))


def fixture():
    return dict(completed=True,GPU_UUID='leased',capability=[12,0],model_quality_qualified=False,useful_32K_MFU_qualified=False,
        cases=[dict(key=key,batch=batch,repeat_stable=True,median_GPU_ms=1.,output_N=5376,input_K=21504,
            historical_native_gate_passed=key!='35',first_row_mismatches=1 if batch==2 else 0,
            intra_batch_mismatches=0,all_rows_mismatches_to_M1=batch if batch==2 else 0)
            for key in MODULE['KEYS'] for batch in MODULE['BATCHES']])


class Audit(unittest.TestCase):
    def test_geometry_drift_is_evidence_not_model_quality_failure(self):
        report=MODULE['summarize'](fixture(),'leased')
        self.assertEqual(len(report['geometry_changes']),6)
        self.assertEqual(report['historical_native_gate_failed_keys'],['35'])
        self.assertFalse(report['useful_32K_MFU_qualified'])
        self.assertEqual(len(report['operation_rates']),54)

    def test_reject_incomplete_duplicate_unstable_or_overclaimed(self):
        for mutation in ('missing','duplicate','unstable','quality','UUID'):
            value=copy.deepcopy(fixture())
            if mutation=='missing':value['cases'].pop()
            elif mutation=='duplicate':value['cases'][-1]=value['cases'][0]
            elif mutation=='unstable':value['cases'][0]['repeat_stable']=False
            elif mutation=='quality':value['model_quality_qualified']=True
            else:value['GPU_UUID']='unleased'
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):MODULE['summarize'](value,'leased')

    def test_reject_zero_operation_time(self):
        value=fixture();value['cases'][0]['median_GPU_ms']=0
        with self.assertRaises(ValueError):MODULE['summarize'](value,'leased')


if __name__=='__main__':unittest.main()
