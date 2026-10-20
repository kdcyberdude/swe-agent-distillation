"""Protocol selection, original harness identity and MTP2 prelaunch regressions."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import inference_adk_qat_quality as original
import inference_adk_qat_quality_v2 as candidate
import inference_adk_qat_mtp2_quality_v2 as mtp2


class Protocol(unittest.TestCase):
    def test_original_campaign_and_summary_code_objects_and_globals_preserved(self):
        original_assess=original.assess
        original_summary=original.summary
        summary,campaign=candidate.functions()
        self.assertIs(summary.__code__,original.summary.__code__)
        self.assertIs(campaign.__code__,original.campaign.__code__)
        self.assertIs(summary.__globals__['assess'],candidate.assess)
        self.assertIs(campaign.__globals__['summary'],summary)
        self.assertIs(original.assess,original_assess)
        self.assertIs(original.summary,original_summary)
        for name in ('inputs','payload','balanced_order','post','sandbox','numeric_answer'):
            self.assertIs(campaign.__globals__[name],original.campaign.__globals__[name])

    def test_equal_scores_pass_prospective_summary_and_retain_old_uncertainty(self):
        expected={(kind,index) for kind,count in original.COUNTS.items() for index in range(count)}
        rows=[dict(dataset=kind,index=index,passed=True,reference_passed=True) for kind,index in expected]
        summary,_=candidate.functions()
        result=summary(rows,expected,'candidate')
        self.assertTrue(result['complete'] and result['paired_quality_passed'])
        self.assertEqual(result['paired_quality']['protocol'],candidate.PROTOCOL)
        self.assertEqual(result['paired_quality']['population_confidence']['verdict'],'inconclusive')
        self.assertFalse(original.summary(rows,expected,'candidate')['paired_quality_passed'])
        changed=deepcopy(rows);next(row for row in changed if row['dataset']=='retrieval')['passed']=False
        self.assertFalse(summary(changed,expected,'candidate')['paired_quality_passed'])
        self.assertFalse(summary(rows[:-1],expected,'candidate')['paired_quality_passed'])

    def test_protocol_is_explicit_before_harness_or_MTP_input_execution(self):
        for quality in ({},dict(mode='candidate'),dict(protocol=candidate.PROTOCOL,mode='reference')):
            with self.subTest(quality=quality),patch.object(candidate,'functions') as launch:
                with self.assertRaisesRegex(ValueError,'explicit prospective'):
                    candidate.campaign(dict(quality=quality),{},None)
                launch.assert_not_called()
            with patch.object(mtp2,'validate_joint') as witness:
                with self.assertRaisesRegex(ValueError,'explicit prospective'):
                    mtp2.validate(dict(quality=quality))
                witness.assert_not_called()

    def test_joint_native_two_draft_and_full_corpus_checks_fail_before_launch(self):
        spec=dict(quality=dict(protocol=candidate.PROTOCOL,mode='candidate'))
        for failure in (None,'joint','native','corpus'):
            with self.subTest(failure=failure):
                events=[]
                def step(name):
                    def invoke(value,**kwargs):
                        self.assertEqual(value,spec['quality'] if name=='corpus' else spec)
                        self.assertEqual(kwargs,dict(draft_tokens=2) if name=='native' else {})
                        events.append(name)
                        if failure==name:raise ValueError('changed '+name)
                    return invoke
                with patch.object(mtp2,'validate_joint',step('joint')),patch.object(
                        mtp2,'validate_inputs',step('native')),patch.object(mtp2,'inputs',step('corpus')):
                    if failure:
                        with self.assertRaisesRegex(ValueError,'changed '+failure):mtp2.validate(spec)
                    else:mtp2.validate(spec)
                order=['joint','native','corpus']
                self.assertEqual(events,order if failure is None else order[:order.index(failure)+1])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Protocol))
    (args.output/'completion.json').write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),GPU_initialized=False),indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
