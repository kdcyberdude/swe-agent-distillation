import copy
from pathlib import Path
import runpy
import unittest

AUDIT=runpy.run_path(str(Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation/audit_long_context_v2.py'))


def response():
    return dict(reply=dict(choices=[dict(token_ids=[1],text='x',finish_reason='stop',logprobs=dict(top_logprobs=[{str(i):-float(i) for i in range(5)}]))]))


class IndependentAudit(unittest.TestCase):
    def test_exact_and_tolerated_logprob_matches(self):
        a=response();b=copy.deepcopy(a);self.assertTrue(AUDIT['frozen'](a,b))
        b['reply']['choices'][0]['logprobs']['top_logprobs'][0]['0']=.0004
        self.assertTrue(AUDIT['frozen'](a,b))

    def test_changed_topset_tokens_finish_nonfinite_or_excess_logprob_rejected(self):
        for fault in ('keys','tokens','finish','nonfinite','logprob'):
            a=response();b=copy.deepcopy(a);choice=b['reply']['choices'][0];lp=choice['logprobs']['top_logprobs'][0]
            if fault=='keys':lp['other']=lp.pop('0')
            elif fault=='tokens':choice['token_ids']=[2]
            elif fault=='finish':choice['finish_reason']='length'
            elif fault=='nonfinite':lp['0']=float('nan')
            else:lp['0']=.0006
            with self.subTest(fault=fault):self.assertFalse(AUDIT['frozen'](a,b))

    def test_http_peak_is_observed_from_intervals(self):
        self.assertEqual(AUDIT['peak']([dict(before_ns=i,after_ns=10+i) for i in range(6)]),6)
        self.assertEqual(AUDIT['peak']([dict(before_ns=i*2,after_ns=i*2+1) for i in range(6)]),1)
        with self.assertRaises(ValueError):AUDIT['peak']([dict(before_ns=2,after_ns=1)])

# Replay real controller artifacts through the separate auditor, with CPU-only HTTP fixtures.
class ProtocolReplay(unittest.TestCase):
    def test_correct_native_variation_and_actual_work_are_independently_closed(self):
        import contextlib
        import io
        import json
        import tempfile
        from unittest.mock import patch
        from inference_adk_flops import request_flops
        import test_inference_adk_31b_long_context_screen_v2 as fixtures
        source_root=Path(__file__).resolve().parents[2]
        ledger=json.loads((source_root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/ten_minute/readout10_31b_qualified_native_v1.json').read_text())['model_matrix_ledger']
        auditor=AUDIT['audit'];g=auditor.__globals__;old_root,old_here=g['ROOT'],g['HERE']
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);run=root/'run'
            fixtures.LongContext().run_case(run)
            here=root/'benchmarks/inference_records/performance/CPU/preparation';here.mkdir(parents=True)
            spec=dict(reference_requests=str(run/'inputs.jsonl'),b1_reference=dict(outputs=str(run/'outputs.jsonl')),
                datasets=[dict(name='retrieval',path=str(run/'public.jsonl'),sha256=AUDIT['sha'](run/'public.jsonl'))],overrides=dict(model='fixture'))
            (here/'long_context_spec_v2.json').write_text(json.dumps(spec))
            job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-original-near32k-isolated-screen-20261018-v2';(job/'worker').mkdir(parents=True)
            (job/'receipt.json').write_text(json.dumps(dict(exit_code=0)))
            (job/'job.json').write_text(json.dumps(dict(source_sha256={})))
            (job/'worker/campaign_location.json').write_text(json.dumps(dict(directory=str(run))))
            retainer=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py';retainer.parent.mkdir(parents=True)
            retainer.write_text((source_root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py').read_text())
            measurements={}
            for name in ('native_before','isolated6','native_after'):
                phase=json.loads((run/'long_context_screen'/(name+'.json')).read_text());wall=phase['end_monotonic']-phase['start_monotonic']
                work=sum(request_flops(ledger,31489,0,len(r['reply']['choices'][0]['token_ids']))['total'] for r in phase['responses'])
                measurements[name]=dict(wall_seconds=wall,useful_FLOPs=work,useful_BF16_reference_MFU_pct=100*work/(wall*1124.1e12),
                    hardware=dict(all_six_DRAM_PCIe_coverage_passed=True),power_energy=dict(min_power_coverage=1.))
            path=job/'worker/diagnostic_measurement.json';path.write_text(json.dumps(measurements))
            g['ROOT'],g['HERE']=root,here
            try:
                with contextlib.redirect_stdout(io.StringIO()):result=auditor()
                self.assertTrue(result['short_screen_passed']);self.assertFalse(result['sustained_50pct_qualified'])
                self.assertEqual(result['original_natural_replies_verified'],21)
                (job/'receipt.json').write_text(json.dumps(dict(exit_code=1)))
                (job/'log.txt').write_text("KeyError: 'budget_exhausted'\n")
                summary=json.loads((run/'summary.json').read_text());summary.pop('budget_exhausted')
                (run/'summary.json').write_text(json.dumps(summary))
                (here/'long_context_recovered_measurements_v2.json').write_text(json.dumps(dict(measurements=measurements)))
                with contextlib.redirect_stdout(io.StringIO()):recovered=auditor(recover_reporting=True)
                self.assertTrue(recovered['short_screen_passed']);self.assertFalse(recovered['runtime_completed'])
                self.assertEqual(recovered['original_queue_exit_code'],1)
                (job/'log.txt').write_text('Unrelated failure\n')
                with self.assertRaisesRegex(ValueError,'summary-schema'):auditor(recover_reporting=True)
                (job/'receipt.json').write_text(json.dumps(dict(exit_code=0)))
                measurements['isolated6']['useful_FLOPs']+=1;path.write_text(json.dumps(measurements))
                with self.assertRaisesRegex(ValueError,'useful-work numerator'):auditor()
            finally:g['ROOT'],g['HERE']=old_root,old_here


if __name__=='__main__':unittest.main()
